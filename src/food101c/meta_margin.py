"""
Family-conformal margin for label-free regressed thresholds (RTC-FC), CPU only, from
stored logits. Written 2026-12-21; the rule below was fixed before it was run on any
test stream.

Idea. A label-free threshold regressor (here RTC-MSE: least squares of the oracle
logit-threshold on the six window statistics of RTC) is fitted on labeled training
shift families. Treat each training family f = 1..F as one exchangeable draw of a
"shift family". For each f, fit the regressor on the other F - 1 families and compute
the score

    S_f = max over the severities of f of the smallest logit offset m such that the
          stream coverage with tau'(m) = min(tau_D, sigmoid(phi . beta - m)) is >= 1 - alpha.

The margin is the conformal quantile M = S_(k), k = ceil((F + 1)(1 - delta)), of the F
scores. The deployed rule is tau = min(tau_D, sigmoid(phi . beta_all - M)) with beta_all
fitted on all F families.

Guarantee (conditional on an assumption that cannot be checked without labels): if the
test family's score is exchangeable with the F training scores, then with probability
at least 1 - delta over the draw of the family, every severity of the test family
reaches stream coverage >= 1 - alpha (split-conformal argument at the family level, as
in two-layer hierarchical conformal prediction, Dunn, Wasserman and Ramdas; the LOFO
scores make it a cross-conformal style approximation because beta_all uses all F
families). The ImageNet-C test corruptions are NOT a random draw from the same family
distribution as the training families, so the guarantee is a stated assumption here,
and the measured fraction of test families that meet it is the evidence.

Fixed settings: alpha = 0.10, delta = 0.10 (F = 12 gives k = 12, the largest score),
window = the window RTC selected for the same kind and seed in the protocol-B tuning
(read from the tune pickle, so no new choice), offset grid -3 to 6 in steps of 0.02.

Usage:
  FOOD101_CACHE=<dir> RESULTS_ROOT=<out> python -m src.food101c.meta_margin --ckpt ft_seed0 --seed 0 --protocol testpool
"""

import argparse
import math
import os
import pickle
import time

import numpy as np

from .rescore_cpu import ensure_labels, install_stubs

ALPHA, DELTA = 0.10, 0.10
GRID = np.round(np.arange(-3.0, 6.0001, 0.02), 2)


def required_offset(P, ys, nc, tau, tau_D, lf):
    """Smallest m on GRID with coverage(min(tau_D, sigmoid(logit(tau_raw) - m))) >= 1 - alpha on the
    shifted part. tau is the uncapped regressor threshold per sample."""
    Ps, yy = P[nc:], ys[nc:]
    pt = Ps[np.arange(len(yy)), yy]
    z = lf.logit(np.clip(tau[nc:], 1e-6, 1 - 1e-6))
    for m in GRID:
        t = np.minimum(tau_D, lf.sigmoid(z - m))
        if (pt >= t).mean() >= 1 - ALPHA:
            return float(m)
    return float("inf")


def main():
    install_stubs()
    ensure_labels()
    from . import bench
    from . import labelfree as lf
    from . import data
    from .common import env_info, write_json
    from .streams import BATCH

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="testpool")
    args = ap.parse_args()
    fit, rule = bench.PROTOCOLS[args.protocol]
    sfx = "_" + args.protocol
    t0 = time.time()
    st = bench.Store(args.ckpt, args.seed)
    cal = st.calibration(fit)
    tau_D = lf.split_tau(cal[2], ALPHA)
    t_atc = lf.atc_threshold(cal[0], cal[1])
    with open(os.path.join(data.cache_dir(), f"rtc_{args.ckpt}_seed{args.seed}{sfx}.pkl"), "rb") as f:
        tuned = pickle.load(f)
    out = {"experiment": "meta_margin", "tag": "MEASURED", "environment": env_info(), "checkpoint": args.ckpt,
           "seed": args.seed, "alpha": ALPHA, "delta": DELTA, "protocol_name": args.protocol, "tau_D": tau_D,
           "rule": __doc__, "kinds": {}}
    for kind in [k for k in ("src", "eta") if k in tuned["rtc"]]:
        W = tuned["rtc"][kind].window
        cl = bench.conds(fit)
        streams = {k: st.stream(fit, k[0], k[1], kind) for k in cl}
        feats = {k: lf.window_features(P, BATCH, W, t_atc, ALPHA) for k, (P, ys, nc) in streams.items()}
        rows = {}
        for k, (P, ys, nc) in streams.items():
            pt = P[np.arange(len(ys)), ys][nc:]
            rows[k] = lf.training_rows(feats[k], nc, BATCH, W, pt, ALPHA)
        fams = sorted({k[0] for k in cl if k[0] != "clean"})

        def fit_on(keys):
            F = np.concatenate([rows[k][0] for k in keys])
            t = np.concatenate([rows[k][1] for k in keys])
            w = np.concatenate([np.full(len(rows[k][1]), 1.0 / max(1, len(rows[k][1]))) for k in keys])
            return lf.RTCMSE(np.inf, t_atc, ALPHA, W, 0.5).fit(F, t, w)   # uncapped; cap applied below

        scores, per_fam = [], {}
        for fam in fams:
            m = fit_on([k for k in cl if k[0] != fam])
            req = {}
            for k in [k for k in cl if k[0] == fam]:
                P, ys, nc = streams[k]
                req[f"s{k[1]}"] = required_offset(P, ys, nc, m.tau(P, feats[k]), tau_D, lf)
            per_fam[fam] = req
            scores.append(max(req.values()))
        scores = np.array(scores)
        kq = math.ceil((len(scores) + 1) * (1 - DELTA))
        M = float(np.sort(scores)[kq - 1]) if kq <= len(scores) else float("inf")
        model = fit_on(cl)
        abl = {}
        for dl in (0.2, 0.3):
            kd = math.ceil((len(scores) + 1) * (1 - dl))
            abl[f"rtc_fc_delta{dl}"] = float(np.sort(scores)[kd - 1])
        res = {}
        fam_ok = {}
        for k in bench.conds("test"):
            P, ys, nc = st.stream("test", k[0], k[1], kind) if kind == "src" or os.path.exists(
                bench.eta_path(st.eta_ckpt, "test", st.seed, k[0], k[1])) else (None, None, None)
            if P is None:
                continue
            z = lf.logit(np.clip(model.tau(P), 1e-6, 1 - 1e-6))
            r = {"rtc_fc": bench.metrics(*lf.eval_sets(P, ys, np.minimum(tau_D, lf.sigmoid(z - M))), nc),
                 "rtc_mse_nomargin": bench.metrics(*lf.eval_sets(P, ys, np.minimum(tau_D, lf.sigmoid(z))), nc)}
            for dname, Md in abl.items():          # ablation: other delta levels (k = 11, 10)
                r[dname] = bench.metrics(*lf.eval_sets(P, ys, np.minimum(tau_D, lf.sigmoid(z - Md))), nc)
            res[f"{k[0]}/s{k[1]}"] = r
        keys = [k for k in res if not k.startswith("clean/")]
        summ = {}
        for meth in ["rtc_fc", "rtc_mse_nomargin"] + list(abl):
            cov = np.array([res[k][meth]["coverage"] for k in keys])
            size = np.array([res[k][meth]["set_size"] for k in keys])
            fams_t = sorted({k.split("/")[0] for k in keys})
            fam_min = {f: float(min(res[k][meth]["coverage"] for k in keys if k.startswith(f + "/"))) for f in fams_t}
            summ[meth] = {"mean_coverage": float(cov.mean()), "mean_set_size": float(size.mean()),
                          "min_coverage": float(cov.min()), "frac_cov_ge_0.88": float((cov >= 0.88).mean()),
                          "frac_cov_ge_0.90": float((cov >= 0.90).mean()),
                          "frac_test_families_all_sev_ge_0.90": float(np.mean([v >= 0.90 for v in fam_min.values()])),
                          "family_min_coverage": fam_min,
                          "severity5": {"coverage": float(np.mean([res[k][meth]["coverage"] for k in keys if k.endswith("/s5")])),
                                        "set_size": float(np.mean([res[k][meth]["set_size"] for k in keys if k.endswith("/s5")]))}}
        out["kinds"][kind] = {"window": W, "train_family_scores": dict(zip(fams, scores.tolist())),
                              "train_required_offsets": per_fam, "k": kq, "margin": M, "ablation_margins": abl,
                              "summary": summ, "per_condition": res}
        print(f"[{kind}] W={W} margin={M:.2f} scores={np.round(scores, 2).tolist()}", flush=True)
        for meth, d in summ.items():
            print(f"  {meth:18s} cov {d['mean_coverage']:.4f} size {d['mean_set_size']:.2f} min {d['min_coverage']:.3f} "
                  f">=.90 {d['frac_cov_ge_0.90']:.2f} fam_ok {d['frac_test_families_all_sev_ge_0.90']:.2f}", flush=True)
    out["runtime_s"] = time.time() - t0
    write_json(out, f"results/food101c/meta_margin_{args.ckpt}_seed{args.seed}{sfx}.json")


if __name__ == "__main__":
    main()
