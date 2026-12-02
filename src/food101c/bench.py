"""
Food-101-C online / label-free conformal benchmark (CPU, from cached logits).

alpha = 0.10 (target coverage 0.90), THR / LAC sets {y : p_y >= tau}, calibration
on the clean labeled val split (7,575 images held out from training).

Streams (src/food101c/streams.py): per seed, n_clean clean images then n_shift
images under one condition; metrics are computed on the shifted part.

Methods
  label-free, source model (no adaptation):
    splitcp      static split CP threshold tau_D
    ecp1, ecp2   ECP (Kasa et al. 2025), linear / quadratic entropy scaling
    wcp          weighted CP with a label-free logistic domain classifier
    rtc          regressed-threshold conformal (this work)
  label-free, ETA-adapted model (EATA without Fisher, official EACP settings):
    eta_splitcp  tau_D on ETA logits
    eacp1, eacp2 EACP (paper rule, max(1, u)); eacp2_code: official-code rule (no max)
    rtc_eta      this work on ETA logits
  label feedback after every prediction (not label-free; reference):
    ctta_legacy  the original repository update q += gamma (alpha - err) (sign bug)
    ctta_fixed   the corrected update q += gamma (err - alpha) (quantile tracking)
    aci, dtaci   Gibbs and Candes 2021 / 2024
  oracle (uses the test labels of the condition; reference only):
    oracle, oracle_eta  constant threshold = alpha-quantile of the shifted p_true

Modes
  --mode tune : val split, training-only shift families (src/food101c/corruptions.py
                TRAIN_SHIFTS) + clean. Fits / selects RTC (window, rho) by
                leave-one-family-out and the label-feedback step sizes. Writes
                results/food101c/bench_tune_<ckpt>_seed<s>.json and a pickle of the
                fitted RTC models in the cache directory.
  --mode test : test split, clean + 15 corruptions x 5 severities, chosen settings.
                Writes results/food101c/bench_test_<ckpt>_seed<s>.json.
"""

import argparse
import os
import pickle
import time

import numpy as np

from . import conformal_online as co
from . import data
from . import labelfree as lf
from .common import command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS, TRAIN_SHIFTS
from .eta_streams import eta_path
from .make_logits import logits_path
from .streams import BATCH, CFG, base_split, calibration_pool, stream_indices

ALPHA = 0.10
# Protocols (all fixed before any evaluation under them):
#   val           : calibration + fitting on the val split, selection rule A (the first campaign)
#   testpool      : calibration + fitting on the clean test pool disjoint from every evaluation
#                   stream (streams.calibration_pool), selection rule B (worst-case aware)
#   testpool_ruleA: the testpool protocol with rule A (ablation of the rule change)
PROTOCOLS = {"val": ("val", "A"), "val_v2": ("val", "A"), "testpool": ("testcal", "B"),
             "testpool_ruleA": ("testcal", "A")}   # val_v2: protocol A rerun with the prior-art baselines added
WINDOWS = [256, 512, 1024]
RHOS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
GAMMAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
DTACI_I = [50, 100, 200, 500]


def conds(split):
    cs = TEST_CORRUPTIONS if split == "test" else TRAIN_SHIFTS
    return [("clean", 0)] + [(c, s) for c in cs for s in range(1, 6)]


class Store:
    def __init__(self, ckpt, seed, eta_ckpt=None):
        self.ckpt, self.seed = ckpt, seed
        self.eta_ckpt = eta_ckpt or ckpt
        self.y = {sp: np.load(os.path.join(data.cache_dir(), f"{sp}_labels.npy")) for sp in ["val", "test"]}
        self._clean = {}

    def clean_logits(self, split):
        if split not in self._clean:
            self._clean[split] = np.load(logits_path(self.ckpt, split, "clean", 0)).astype(np.float32)
        return self._clean[split]

    def stream(self, split, name, sev, kind):
        clean, shift = stream_indices(split, self.seed)
        base = base_split(split)
        ys = np.concatenate([self.y[base][clean], self.y[base][shift]])
        if kind == "src":
            zc = self.clean_logits(base)
            zs = zc if sev == 0 else np.load(logits_path(self.ckpt, split, name, sev)).astype(np.float32)
            z = np.concatenate([zc[clean], zs[shift]])
        else:
            z = np.load(eta_path(self.eta_ckpt, split, self.seed, name, sev)).astype(np.float32)
        assert np.isfinite(z).all(), (split, name, sev, kind)
        return lf.softmax(z).astype(np.float32), ys, len(clean)

    def calibration(self, fit="val"):
        if fit == "val":
            zc, yv = self.clean_logits("val"), self.y["val"]
        else:
            pool = calibration_pool()
            zc, yv = self.clean_logits("test")[pool], self.y["test"][pool]
        P = lf.softmax(zc)
        pt = P[np.arange(len(yv)), yv]
        return P, yv, pt


def metrics(cov, size, n_clean):
    c, s = np.asarray(cov, float)[n_clean:], np.asarray(size, float)[n_clean:]
    h = len(c) // 2
    return {"coverage": float(c.mean()), "set_size": float(s.mean()), "median_set_size": float(np.median(s)),
            "coverage_second_half": float(c[h:].mean()), "coverage_first512": float(c[:512].mean()),
            "set_size_second_half": float(s[h:].mean()),
            "clean_prefix_coverage": float(np.asarray(cov, float)[:n_clean].mean()),
            "clean_prefix_set_size": float(np.asarray(size, float)[:n_clean].mean())}


# ----------------------------------------------------------------------------
# tuning on the val split (training-only shifts)
# ----------------------------------------------------------------------------

def family(name):
    return "clean" if name == "clean" else name


def select(grid, rule):
    """Rule A: min LOFO mean size s.t. LOFO mean cov >= 0.90 and >= 90% of held-out conditions >= 0.85
    (else max LOFO mean coverage). Rule B: min LOFO mean size s.t. LOFO mean cov >= 0.90 and LOFO
    10th-percentile condition coverage >= 0.88; else, among mean cov >= 0.90, max 10th percentile;
    else max LOFO mean coverage."""
    if rule == "A":
        feas = [g for g in grid if g["lofo_mean_coverage"] >= 1 - ALPHA and g["lofo_frac_cov_ge_0.85"] >= 0.9]
        return (min(feas, key=lambda g: g["lofo_mean_set_size"]) if feas
                else max(grid, key=lambda g: g["lofo_mean_coverage"])), bool(feas)
    ok = [g for g in grid if g["lofo_mean_coverage"] >= 1 - ALPHA]
    feas = [g for g in ok if g["lofo_q10_coverage"] >= 0.88]
    if feas:
        return min(feas, key=lambda g: g["lofo_mean_set_size"]), True
    if ok:
        return max(ok, key=lambda g: g["lofo_q10_coverage"]), False
    return max(grid, key=lambda g: g["lofo_mean_coverage"]), False


def tune_rtc(st, kind, tau_D, t_atc, fit="val", rule="A"):
    cl = conds(fit)
    streams = {k: st.stream(fit, k[0], k[1], kind) for k in cl}
    windows = [W for W in WINDOWS if W <= CFG[fit]["n_shift"] // 2]
    feats = {}
    for W in windows:
        feats[W] = {k: lf.window_features(P, BATCH, W, t_atc, ALPHA) for k, (P, ys, nc) in streams.items()}
    rows = {}
    for W in windows:
        for k, (P, ys, nc) in streams.items():
            pt = P[np.arange(len(ys)), ys][nc:]
            Fk, tk = lf.training_rows(feats[W][k], nc, BATCH, W, pt, ALPHA)
            rows[(W, k)] = (Fk, tk)
    fams = sorted({k[0] for k in cl if k[0] != "clean"})
    grid = []
    for W in windows:
        for rho in RHOS:
            covs, sizes = [], []
            per_fam = {}
            for f in fams:
                tr = [k for k in cl if k[0] != f]
                F = np.concatenate([rows[(W, k)][0] for k in tr])
                t = np.concatenate([rows[(W, k)][1] for k in tr])
                wts = np.concatenate([np.full(len(rows[(W, k)][1]), 1.0 / max(1, len(rows[(W, k)][1]))) for k in tr])
                m = lf.RTC(tau_D, t_atc, ALPHA, W, rho).fit(F, t, wts)
                for k in [k for k in cl if k[0] == f]:
                    P, ys, nc = streams[k]
                    cov, size = lf.eval_sets(P, ys, m.tau(P, feats[W][k]))
                    mt = metrics(cov, size, nc)
                    covs.append(mt["coverage"])
                    sizes.append(mt["set_size"])
                    per_fam[f"{k[0]}/s{k[1]}"] = mt
            covs = np.array(covs)
            grid.append({"window": W, "rho": rho, "lofo_mean_coverage": float(covs.mean()),
                         "lofo_frac_cov_ge_0.85": float((covs >= 0.85).mean()),
                         "lofo_min_coverage": float(covs.min()), "lofo_mean_set_size": float(np.mean(sizes)),
                         "lofo_q10_coverage": float(np.quantile(covs, 0.1)),
                         "per_condition": per_fam})
            print(f"[tune rtc/{kind}] W={W} rho={rho}: LOFO cov {covs.mean():.4f} (min {covs.min():.3f}, "
                  f">=0.85 {np.mean(covs >= 0.85):.2f}) size {np.mean(sizes):.2f}", flush=True)
    pick, feas = select(grid, rule)
    W, rho = pick["window"], pick["rho"]
    F = np.concatenate([rows[(W, k)][0] for k in cl])
    t = np.concatenate([rows[(W, k)][1] for k in cl])
    wts = np.concatenate([np.full(len(rows[(W, k)][1]), 1.0 / max(1, len(rows[(W, k)][1]))) for k in cl])
    model = lf.RTC(tau_D, t_atc, ALPHA, W, rho).fit(F, t, wts)
    # ablation and prior-art regression baselines, fitted on exactly the same rows / window
    extras = {"rtc_mse": lf.RTCMSE(tau_D, t_atc, ALPHA, W, rho).fit(F, t, wts)}
    extras["sac_cp"] = lf.SACCP(ALPHA, W).fit([(P[nc:], ys[nc:]) for k, (P, ys, nc) in streams.items()])
    close = {"speckle_noise", "gaussian_blur"}       # nearest relatives of test noise / defocus blur
    keep = [k for k in cl if k[0] not in close]
    extras["rtc_noclose"] = lf.RTC(tau_D, t_atc, ALPHA, W, rho).fit(
        np.concatenate([rows[(W, k)][0] for k in keep]), np.concatenate([rows[(W, k)][1] for k in keep]),
        np.concatenate([np.full(len(rows[(W, k)][1]), 1.0 / max(1, len(rows[(W, k)][1]))) for k in keep]))
    kgrid = []
    for kk in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]:
        covs, sizes = [], []
        for k, (P, ys, nc) in streams.items():
            if k[1] == 0:
                continue
            mt = metrics(*lf.eval_sets(P, ys, lf.ecp_tau(P, tau_D, ALPHA, BATCH, kk)), nc)
            covs.append(mt["coverage"])
            sizes.append(mt["set_size"])
        covs = np.array(covs)
        kgrid.append({"window": None, "rho": kk, "lofo_mean_coverage": float(covs.mean()),
                      "lofo_frac_cov_ge_0.85": float((covs >= 0.85).mean()), "lofo_min_coverage": float(covs.min()),
                      "lofo_q10_coverage": float(np.quantile(covs, 0.1)), "lofo_mean_set_size": float(np.mean(sizes))})
    kpick, _ = select(kgrid, rule)
    extras["ecp_tuned"] = lf.ECPK(tau_D, ALPHA, kpick["rho"])
    conf_src = float(st.calibration(fit)[0].max(1).mean())
    for bk in ["chr-", "dcr"]:
        b = lf.RegressedThresholdBaseline(bk, tau_D, conf_src, W)
        Fb, tb = [], []
        for k, (P, ys, nc) in streams.items():
            pt = P[np.arange(len(ys)), ys][nc:]
            f_, t_ = lf.training_rows(b.features(P), nc, BATCH, W, pt, ALPHA)
            Fb.append(f_)
            tb.append(lf.sigmoid(t_))
        wb = np.concatenate([np.full(len(x), 1.0 / max(1, len(x))) for x in tb])
        extras[bk] = b.fit(np.concatenate(Fb), np.concatenate(tb), wb)
    summary = {"chosen": {"window": W, "rho": rho, "feasible": bool(feas)},
               "rule": rule, "rule_text": select.__doc__, "fit_split": fit,
               "beta": model.beta.tolist(), "feature_names": lf.FEATURE_NAMES,
               "feature_mu": model.mu.tolist(), "feature_sd": model.sd.tolist(),
               "grid": [{k: v for k, v in g.items() if k != "per_condition"} for g in grid],
               "chosen_per_condition_lofo": pick["per_condition"]}
    return model, summary, extras


def tune_feedback(st, tau_D, cal_pt, fit="val"):
    cl = [k for k in conds(fit) if k[1] > 0]
    PT, PS = [], []
    for k in cl:
        P, ys, nc = st.stream(fit, k[0], k[1], "src")
        PT.append(P[np.arange(len(ys)), ys])
        PS.append(P)
    PT = np.stack(PT)
    nc = st.stream(fit, "clean", 0, "src")[2]
    cal_scores = 1.0 - cal_pt
    q0 = 1.0 - tau_D
    out, chosen = {}, {}
    cands = {"ctta_fixed": [("gamma", g, lambda g=g: co.run_qtrack(PT, q0, ALPHA, g)) for g in GAMMAS],
             "aci": [("gamma", g, lambda g=g: co.run_aci(PT, cal_scores, ALPHA, g)) for g in GAMMAS],
             "dtaci": [("I", i, lambda i=i: co.run_dtaci(PT, cal_scores, ALPHA, I=i)) for i in DTACI_I]}
    for name, lst in cands.items():
        rows = []
        for pname, val, fn in lst:
            Q = fn()
            covs, sizes = [], []
            for ci in range(len(cl)):
                tau = 1.0 - Q[ci]
                cov = PT[ci] >= tau
                size = (PS[ci] >= tau[:, None]).sum(1)
                mt = metrics(cov, size, nc)
                covs.append(mt["coverage"])
                sizes.append(mt["set_size"])
            rows.append({pname: val, "mean_coverage": float(np.mean(covs)), "mean_set_size": float(np.mean(sizes))})
            print(f"[tune {name}] {pname}={val}: cov {np.mean(covs):.4f} size {np.mean(sizes):.2f}", flush=True)
        feas = [r for r in rows if r["mean_coverage"] >= 1 - ALPHA]
        pick = min(feas, key=lambda r: r["mean_set_size"]) if feas else max(rows, key=lambda r: r["mean_coverage"])
        chosen[name] = pick
        out[name] = rows
    return chosen, out


# ----------------------------------------------------------------------------
# test
# ----------------------------------------------------------------------------

def run_test(st, tau_D, t_atc, cal, rtc_models, fb, extras=None):
    extras = extras or {}
    P_cal, y_cal, pt_cal = cal
    cal_scores = 1.0 - pt_cal
    q0 = 1.0 - tau_D
    res = {}
    for k in conds("test"):
        key = f"{k[0]}/s{k[1]}"
        t1 = time.time()
        r = {}
        P, ys, nc = st.stream("test", k[0], k[1], "src")
        pt = P[np.arange(len(ys)), ys]
        taus = {
            "splitcp": np.full(len(ys), tau_D),
            "ecp1": lf.ecp_tau(P, tau_D, ALPHA, BATCH, 1),
            "ecp2": lf.ecp_tau(P, tau_D, ALPHA, BATCH, 2),
            "wcp": lf.wcp_tau(P, P_cal, pt_cal, ALPHA, BATCH, seed=st.seed),
            "rtc": rtc_models["src"].tau(P),
            "qtc": lf.qtc_tau(P, P_cal, pt_cal, ALPHA, BATCH, rtc_models["src"].window),
            "ctta_legacy": 1.0 - co.legacy_tracker(pt[None], q0, ALPHA, 0.01)[0],
            "ctta_fixed": 1.0 - co.run_qtrack(pt[None], q0, ALPHA, fb["ctta_fixed"]["gamma"])[0],
            "aci": 1.0 - co.run_aci(pt[None], cal_scores, ALPHA, fb["aci"]["gamma"])[0],
            "dtaci": 1.0 - co.run_dtaci(pt[None], cal_scores, ALPHA, I=fb["dtaci"]["I"])[0],
        }
        for nm, mdl in extras.get("src", {}).items():
            taus[nm] = mdl.tau(P)
        o = np.full(len(ys), tau_D)
        o[nc:] = np.quantile(pt[nc:], ALPHA)
        taus["oracle"] = o
        curves = {}
        for m, tau in taus.items():
            r[m] = metrics(*lf.eval_sets(P, ys, tau), nc)
            if m not in ("ctta_legacy",):
                curves[m] = lf.shift_curve(P, ys, tau, nc).tolist()
        r["_top1_shift"] = float((P[nc:].argmax(1) == ys[nc:]).mean())
        if os.path.exists(eta_path(st.eta_ckpt, "test", st.seed, k[0], k[1])):
            Pe, ye, nce = st.stream("test", k[0], k[1], "eta")
            pte = Pe[np.arange(len(ye)), ye]
            o = np.full(len(ye), tau_D)
            o[nce:] = np.quantile(pte[nce:], ALPHA)
            taus_e = {
                "eta_splitcp": np.full(len(ye), tau_D),
                "eacp1": lf.ecp_tau(Pe, tau_D, ALPHA, BATCH, 1),
                "eacp2": lf.ecp_tau(Pe, tau_D, ALPHA, BATCH, 2),
                "eacp2_code": lf.ecp_tau(Pe, tau_D, ALPHA, BATCH, 2, paper_max=False),
                "rtc_eta": rtc_models["eta"].tau(Pe) if "eta" in rtc_models else None,
                "oracle_eta": o,
            }
            if "eta" in rtc_models:
                taus_e["qtc_eta"] = lf.qtc_tau(Pe, P_cal, pt_cal, ALPHA, BATCH, rtc_models["eta"].window)
            for nm, mdl in extras.get("eta", {}).items():
                taus_e[nm + "_eta"] = mdl.tau(Pe)
            for m, tau in taus_e.items():
                if tau is not None:
                    r[m] = metrics(*lf.eval_sets(Pe, ye, tau), nce)
                    curves[m] = lf.shift_curve(Pe, ye, tau, nce).tolist()
            r["_top1_shift_eta"] = float((Pe[nce:].argmax(1) == ye[nce:]).mean())
        r["_curve"] = curves
        res[key] = r
        print(f"[test] {key} ({time.time()-t1:.0f}s) " + " ".join(
            f"{m}={v['coverage']:.3f}/{v['set_size']:.1f}" for m, v in r.items() if not m.startswith("_")), flush=True)
    return res


def summarize(res):
    keys = [k for k in res if not k.startswith("clean/")]
    methods = sorted({m for k in keys for m in res[k] if not m.startswith("_")})
    out = {}
    for m in methods:
        kk = [k for k in keys if m in res[k]]
        cov = np.array([res[k][m]["coverage"] for k in kk])
        size = np.array([res[k][m]["set_size"] for k in kk])
        d = {"n_conditions": len(kk), "mean_coverage": float(cov.mean()), "mean_set_size": float(size.mean()),
             "median_condition_set_size": float(np.median(size)),
             "min_coverage": float(cov.min()), "frac_cov_ge_0.85": float((cov >= 0.85).mean()),
             "frac_cov_ge_0.88": float((cov >= 0.88).mean()),
             "mean_abs_coverage_gap": float(np.abs(cov - (1 - ALPHA)).mean()),
             "mean_coverage_second_half": float(np.mean([res[k][m]["coverage_second_half"] for k in kk])),
             "per_severity": {}, "per_corruption": {}}
        for s in range(1, 6):
            ks = [k for k in kk if k.endswith(f"/s{s}")]
            d["per_severity"][s] = {"coverage": float(np.mean([res[k][m]["coverage"] for k in ks])),
                                    "set_size": float(np.mean([res[k][m]["set_size"] for k in ks]))}
        for c in TEST_CORRUPTIONS:
            ks = [k for k in kk if k.startswith(c + "/")]
            d["per_corruption"][c] = {"coverage": float(np.mean([res[k][m]["coverage"] for k in ks])),
                                      "set_size": float(np.mean([res[k][m]["set_size"] for k in ks]))}
        if "clean/s0" in res and m in res["clean/s0"]:
            d["clean_control"] = res["clean/s0"][m]
        cks = [k for k in kk if m in res[k].get("_curve", {})]
        if cks:
            curve = np.mean([np.array(res[k]["_curve"][m]) for k in cks], axis=0)
            d["oracle_matched"] = {"note": "operating point set with test labels: one logit shift delta per method "
                                           "for all conditions; efficiency comparison only, not deployable",
                                   "mean_curve": curve.tolist(), "deltas": lf.DELTAS.tolist(),
                                   **{f"set_size_at_{c}": lf.size_at_coverage(curve, c) for c in (0.90, 0.93, 0.95)}}
        out[m] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "test"], required=True)
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-eta", action="store_true")
    ap.add_argument("--protocol", choices=sorted(PROTOCOLS), default="val")
    args = ap.parse_args()
    fit, rule = PROTOCOLS[args.protocol]
    sfx = "" if args.protocol == "val" else "_" + args.protocol
    t0 = time.time()
    st = Store(args.ckpt, args.seed)
    cal = st.calibration(fit)
    tau_D = lf.split_tau(cal[2], ALPHA)
    t_atc = lf.atc_threshold(cal[0], cal[1])
    cov_cal = float((cal[2] >= tau_D).mean())
    pkl = os.path.join(data.cache_dir(), f"rtc_{args.ckpt}_seed{args.seed}{sfx}.pkl")
    tag = f"{args.ckpt}_seed{args.seed}{sfx}"
    base = {"tag": "MEASURED", "command": command_line(), "environment": env_info(), "checkpoint": args.ckpt,
            "seed": args.seed, "alpha": ALPHA, "tau_D": tau_D, "t_atc": t_atc,
            "protocol_name": args.protocol, "fit_split": fit, "selection_rule": rule,
            "calibration": {"split": "val (75 per class of official train, held out from training)" if fit == "val"
                            else "clean test pool disjoint from every evaluation stream (streams.calibration_pool)",
                            "n": int(len(cal[1])), "in_sample_coverage": cov_cal}}
    if args.mode == "tune":
        models, summ, extras = {}, {}, {}
        kinds = ["src"] + ([] if args.no_eta else ["eta"])
        for kind in kinds:
            models[kind], summ[kind], extras[kind] = tune_rtc(st, kind, tau_D, t_atc, fit, rule)
        chosen, rows = tune_feedback(st, tau_D, cal[2], fit)
        with open(pkl, "wb") as f:
            pickle.dump({"rtc": models, "feedback": chosen, "extras": extras}, f)
        write_json({"experiment": "bench_tune", **base, "rtc": summ, "feedback_chosen": chosen,
                    "feedback_grid": rows, "protocol": __doc__, "runtime_s": time.time() - t0},
                   f"results/food101c/bench_tune_{tag}.json")
        return
    with open(pkl, "rb") as f:
        tuned = pickle.load(f)
    res = run_test(st, tau_D, t_atc, cal, tuned["rtc"], tuned["feedback"], tuned.get("extras", {}))
    summ = summarize(res)
    for v in res.values():
        v.pop("_curve", None)          # per-condition curves are summarized, not stored
    for m, d in sorted(summ.items(), key=lambda kv: kv[0]):
        print(f"{m:12s} cov {d['mean_coverage']:.4f} size {d['mean_set_size']:.2f} min {d['min_coverage']:.3f} "
              f"s5 cov {d['per_severity'][5]['coverage']:.3f} s5 size {d['per_severity'][5]['set_size']:.2f}", flush=True)
    write_json({"experiment": "bench_test", **base, "rtc_settings": {k: {"window": v.window, "rho": v.rho}
                                                                       for k, v in tuned["rtc"].items()},
                "feedback_settings": tuned["feedback"], "protocol": __doc__, "summary": summ,
                "per_condition": res, "runtime_s": time.time() - t0},
               f"results/food101c/bench_test_{tag}.json")


if __name__ == "__main__":
    main()
