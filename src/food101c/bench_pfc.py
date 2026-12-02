"""
Proxy-feedback conformal (PFC) stage on Food-101-C, protocol B (EVIDENCE.md 8.8, 9).

All methods use identical logits: source-model logits from logits_<ckpt>, ETA logits
from the ETA re-run with the proxy pass (eta_<ckpt>_pfc). Every fitted method (RTC,
CHR-, DCR, SAC-CP, ECP/EACP with tuned k, PFC) is fitted on the protocol-B pool
streams under the training-only shift families; the test corruptions are evaluated
once per seed.

PFC selection (fixed before any test read): alpha_p = 0.10; gamma_p in
{0.002, 0.005, 0.01, 0.02}; margin level kappa in {none (m = 0), 0.5, 0.7, 0.8, 0.9, 1.0},
with m = the kappa-quantile of the held-out-family coupling residuals (-e)_+ of the
OTHER families; rule B of bench.select on leave-one-family-out stream coverage.
eps is reported as the leave-one-family-out coupling residuals (logit units) next
to the implied bound f * (|e| - m)_+ and the realized coverage.

Usage: python -m src.food101c.bench_pfc --mode tune|test --ckpt ft_seed0 --seed 0
"""

import argparse
import os
import pickle
import time

import numpy as np

from . import bench as B
from . import data
from . import labelfree as lf
from .common import command_line, env_info, write_json
from .corruptions import TRAIN_SHIFTS
from .eta_streams import eta_path
from .proxy import proxy_path, rotation_labels
from .streams import BATCH, CFG, base_split, stream_indices

ALPHA = B.ALPHA
ALPHA_P = 0.10
GAMMAS_P = [0.002, 0.005, 0.01, 0.02]
KAPPAS = [None, 0.5, 0.7, 0.8, 0.9, 1.0]


def proxy_stream(st, split, name, sev, kind):
    """Exact-label proxy probability p_r(T_r x_t) along the stream."""
    clean, shift = stream_indices(split, st.seed)
    if kind == "src":
        pc = np.load(proxy_path(st.ckpt, split, "clean", 0)).astype(np.float32)
        ps = pc if sev == 0 else np.load(proxy_path(st.ckpt, split, name, sev)).astype(np.float32)
        Pr = np.concatenate([pc[clean], ps[shift]])
    else:
        Pr = np.load(eta_path(st.eta_ckpt, split, st.seed, name, sev).replace(".npy", "_proxy.npy")).astype(np.float32)
    r = np.concatenate([rotation_labels("clean", 0, clean), rotation_labels(name, sev, shift)])
    assert np.isfinite(Pr).all() and len(Pr) == len(r), (split, name, sev, kind)
    return Pr[np.arange(len(r)), r]


def cond_points(st, fit, kind):
    pts = {}
    for k in B.conds(fit):
        P, ys, nc = st.stream(fit, k[0], k[1], kind)
        pp = proxy_stream(st, fit, k[0], k[1], kind)
        pt = P[np.arange(len(ys)), ys]
        pts[k] = {"x": float(lf.logit(np.quantile(pp[nc:], ALPHA_P))), "y": float(lf.logit(np.quantile(pt[nc:], ALPHA))),
                  "P": P, "ys": ys, "nc": nc, "pp": pp}
    return pts


def tune_pfc(st, fit, kind, tau_D):
    pts = cond_points(st, fit, kind)
    pc = pts[("clean", 0)]
    q0 = float(np.quantile(1.0 - pc["pp"][pc["nc"]:], 1 - ALPHA_P))
    fams = sorted({k[0] for k in pts if k[0] != "clean"})
    # leave-one-family-out coupling residuals e = y - yhat
    resid, coup = {}, {}
    for f in fams:
        tr = [k for k in pts if k[0] != f]
        a, b = lf.PFC.coupling(np.array([pts[k]["x"] for k in tr]), np.array([pts[k]["y"] for k in tr]))
        coup[f] = (a, b)
        for k in [k for k in pts if k[0] == f]:
            resid[k] = pts[k]["y"] - (a + b * pts[k]["x"])
    grid = []
    for g in GAMMAS_P:
        for kap in KAPPAS:
            covs, sizes, per = [], [], {}
            for f in fams:
                others = np.array([-resid[k] for k in resid if k[0] != f])
                m = 0.0 if kap is None else max(0.0, float(np.quantile(others, kap)))
                mdl = lf.PFC(tau_D, ALPHA, ALPHA_P, g, q0)
                mdl.a, mdl.b, mdl.m = coup[f][0], coup[f][1], m
                for k in [k for k in pts if k[0] == f]:
                    d = pts[k]
                    mt = B.metrics(*lf.eval_sets(d["P"], d["ys"], mdl.tau(d["P"], d["pp"])), d["nc"])
                    covs.append(mt["coverage"])
                    sizes.append(mt["set_size"])
                    per[f"{k[0]}/s{k[1]}"] = {**mt, "margin": m, "resid": float(resid[k])}
            covs = np.array(covs)
            grid.append({"window": g, "rho": kap, "gamma_p": g, "kappa": kap,
                         "lofo_mean_coverage": float(covs.mean()), "lofo_frac_cov_ge_0.85": float((covs >= 0.85).mean()),
                         "lofo_min_coverage": float(covs.min()), "lofo_q10_coverage": float(np.quantile(covs, 0.1)),
                         "lofo_mean_set_size": float(np.mean(sizes)), "per_condition": per})
            print(f"[pfc/{kind}] gamma_p={g} kappa={kap}: LOFO cov {covs.mean():.4f} q10 {np.quantile(covs, 0.1):.3f} "
                  f"min {covs.min():.3f} size {np.mean(sizes):.2f}", flush=True)
    pick, feas = B.select(grid, "B")
    allres = np.array([-v for v in resid.values()])
    m = 0.0 if pick["kappa"] is None else max(0.0, float(np.quantile(allres, pick["kappa"])))
    x = np.array([pts[k]["x"] for k in pts])
    y = np.array([pts[k]["y"] for k in pts])
    model = lf.PFC(tau_D, ALPHA, ALPHA_P, pick["gamma_p"], q0).fit(x, y, m)
    # eps next to the bound: per held-out condition, slope f of coverage w.r.t. logit threshold near the
    # coupled threshold (labels used for this diagnostic only), bound f * (-e - m)_+, realized coverage
    diag = {}
    for k, e in resid.items():
        d = pts[k]
        pt = d["P"][np.arange(len(d["ys"])), d["ys"]][d["nc"]:]
        a, b = coup[k[0]]
        yhat = a + b * d["x"] - m
        c1 = (pt >= lf.sigmoid(yhat - 0.1)).mean()
        c2 = (pt >= lf.sigmoid(yhat + 0.1)).mean()
        fslope = float((c1 - c2) / 0.2)
        diag[f"{k[0]}/s{k[1]}"] = {"resid_logit": float(e), "slope_cov_per_logit": fslope,
                                   "bound_deficit": float(fslope * max(0.0, -e - m)),
                                   "lofo_coverage": pick["per_condition"][f"{k[0]}/s{k[1]}"]["coverage"]}
    absr = np.abs(np.array(list(resid.values())))
    summary = {"chosen": {"gamma_p": pick["gamma_p"], "kappa": pick["kappa"], "margin_logit": m, "feasible": feas},
               "coupling": {"a": model.a, "b": model.b}, "q0_proxy": q0, "alpha_p": ALPHA_P,
               "eps_lofo_logit": {"mean_abs": float(absr.mean()), "q90_abs": float(np.quantile(absr, 0.9)),
                                  "max_abs": float(absr.max())},
               "bound_diagnostics": diag,
               "grid": [{k: v for k, v in g.items() if k != "per_condition"} for g in grid],
               "points": {f"{k[0]}/s{k[1]}": {"x": pts[k]["x"], "y": pts[k]["y"]} for k in pts}}
    return model, summary


def run_test(st, tau_D, cal, tuned):
    P_cal, y_cal, pt_cal = cal
    res = {}
    for k in B.conds("test"):
        key = f"{k[0]}/s{k[1]}"
        r, curves = {}, {}
        for kind, sfx in [("src", ""), ("eta", "_eta")]:
            P, ys, nc = st.stream("test", k[0], k[1], kind)
            pp = proxy_stream(st, "test", k[0], k[1], kind)
            pt = P[np.arange(len(ys)), ys]
            taus = {"splitcp" + sfx: np.full(len(ys), tau_D),
                    "rtc" + sfx: tuned["rtc"][kind].tau(P),
                    "qtc" + sfx: lf.qtc_tau(P, P_cal, pt_cal, ALPHA, BATCH, tuned["rtc"][kind].window),
                    "pfc" + sfx: tuned["pfc"][kind].tau(P, pp),
                    "ecp2" + sfx: lf.ecp_tau(P, tau_D, ALPHA, BATCH, 2)}
            for nm, mdl in tuned["extras"][kind].items():
                taus[nm + sfx] = mdl.tau(P)
            o = np.full(len(ys), tau_D)
            o[nc:] = np.quantile(pt[nc:], ALPHA)
            taus["oracle" + sfx] = o
            for m, tau in taus.items():
                r[m] = B.metrics(*lf.eval_sets(P, ys, tau), nc)
                curves[m] = lf.shift_curve(P, ys, tau, nc).tolist()
            r["_proxy_acc_shift" + sfx] = float((pp[nc:] >= 0.5).mean())
        r["_curve"] = curves
        res[key] = r
        print(f"[pfc test] {key} " + " ".join(f"{m}={v['coverage']:.3f}/{v['set_size']:.1f}"
                                            for m, v in r.items() if m in ("rtc", "pfc", "rtc_eta", "pfc_eta", "ecp2_eta")),
              flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "test"], required=True)
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    fit = "testcal"
    st = B.Store(args.ckpt, args.seed, eta_ckpt=args.ckpt + "_pfc")
    cal = st.calibration(fit)
    tau_D = lf.split_tau(cal[2], ALPHA)
    t_atc = lf.atc_threshold(cal[0], cal[1])
    pkl = os.path.join(data.cache_dir(), f"pfc_{args.ckpt}_seed{args.seed}.pkl")
    tag = f"{args.ckpt}_seed{args.seed}_pfc"
    base = {"tag": "MEASURED", "command": command_line(), "environment": env_info(), "checkpoint": args.ckpt,
            "seed": args.seed, "alpha": ALPHA, "tau_D": tau_D, "protocol": "B (clean test pool, rule B)",
            "eta_logits": f"eta_{args.ckpt}_pfc (ETA re-run with the proxy pass; identical for every ETA method)"}
    if args.mode == "tune":
        tuned = {"rtc": {}, "extras": {}, "pfc": {}}
        summ = {"rtc": {}, "pfc": {}}
        for kind in ["src", "eta"]:
            tuned["rtc"][kind], summ["rtc"][kind], tuned["extras"][kind] = B.tune_rtc(st, kind, tau_D, t_atc, fit, "B")
            tuned["pfc"][kind], summ["pfc"][kind] = tune_pfc(st, fit, kind, tau_D)
        with open(pkl, "wb") as f:
            pickle.dump(tuned, f)
        write_json({"experiment": "bench_pfc_tune", **base, "summary": summ, "protocol_text": __doc__,
                    "runtime_s": time.time() - t0}, f"results/food101c/bench_tune_{tag}.json")
        return
    with open(pkl, "rb") as f:
        tuned = pickle.load(f)
    res = run_test(st, tau_D, cal, tuned)
    summ = B.summarize(res)
    for v in res.values():
        v.pop("_curve", None)
    for m in ["rtc", "pfc", "qtc", "chr-", "sac_cp", "rtc_eta", "pfc_eta", "qtc_eta", "chr-_eta", "sac_cp_eta",
              "ecp2_eta", "ecp_tuned_eta"]:
        if m in summ:
            d = summ[m]
            print(f"{m:12s} cov {d['mean_coverage']:.4f} size {d['mean_set_size']:.2f} min {d['min_coverage']:.3f} "
                  f"matched@0.90 {d.get('oracle_matched', {}).get('set_size_at_0.9')}", flush=True)
    write_json({"experiment": "bench_pfc_test", **base, "summary": summ, "per_condition": res,
                "protocol_text": __doc__, "runtime_s": time.time() - t0}, f"results/food101c/bench_test_{tag}.json")


if __name__ == "__main__":
    main()
