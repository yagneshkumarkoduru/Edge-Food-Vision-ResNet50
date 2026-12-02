"""
Food-101-C online conformal benchmark (CPU, from cached logits).

Methods (alpha = 0.10, LAC score):
  static      split CP on clean calibration (no adaptation)
  qtrack      corrected C-TTA quantile tracking (labels, per step)
  aci         ACI (labels)                       dtaci  DtACI (labels)
  ecp1/ecp2   ECP, linear / quadratic entropy scaling (label-free, batch 64)
  eta_static  split CP threshold on ETA-adapted logits
  eacp1/eacp2 EACP = ETA adaptation + ECP (label-free)
  pmc         Posterior-Mass Conformal, this work (label-free)
  pmc_eta     PMC on ETA-adapted logits (label-free)
  oracle      split CP recalibrated on labeled corrupted calibration images (reference only)

Modes:
  --mode tune : val split, 4 held-out validation corruptions; grid-search the
                hyperparameters of qtrack / aci / dtaci / pmc; selection rule:
                smallest mean set size among configs whose mean shifted coverage
                is >= 0.89; writes results/food101c/bench_val_tuning.json
  --mode test : test split, 15 test corruptions x 5 severities, the chosen
                hyperparameters, seeds; writes results/food101c/bench_test.json
"""

import argparse
import itertools
import json
import os
import time

import numpy as np

from . import conformal_online as co
from . import data
from .common import REPO, command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS, VAL_CORRUPTIONS
from .streams import BATCH, N_CLEAN, stream_indices

ALPHA = 0.10
RECOVERY_WINDOW = 256


def load_split(ckpt, split):
    d = os.path.join(data.cache_dir(), f"logits_{ckpt}")
    y = np.load(os.path.join(data.cache_dir(), f"{split}_labels.npy"))
    cs = TEST_CORRUPTIONS if split == "test" else VAL_CORRUPTIONS
    L = {("clean", 0): np.load(os.path.join(d, f"{split}_clean_s0.npy")).astype(np.float32)}
    for c in cs:
        for s in range(1, 6):
            L[(c, s)] = np.load(os.path.join(d, f"{split}_{c}_s{s}.npy")).astype(np.float32)
    return L, y, [(c, s) for c in cs for s in range(1, 6)]


def metrics(cov, size):
    cov = np.asarray(cov, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    sh_c, sh_s = cov[N_CLEAN:], size[N_CLEAN:]
    rt = co.recovery_time(cov, N_CLEAN, 1 - ALPHA, 0.02, RECOVERY_WINDOW)
    return {
        "shift_coverage": float(sh_c.mean()),
        "shift_set_size": float(sh_s.mean()),
        "shift_median_set_size": float(np.median(sh_s)),
        "shift_first512_coverage": float(sh_c[:512].mean()),
        "shift_last1024_coverage": float(sh_c[-1024:].mean()),
        "clean_coverage": float(cov[:N_CLEAN].mean()),
        "clean_set_size": float(size[:N_CLEAN].mean()),
        "recovery_steps": rt,
    }


def run_seed(L, y, conds, split, seed, hp, eta_dir=None, methods=None):
    cal, clean, shift = stream_indices(split, seed)
    idx = np.concatenate([clean, shift])
    ys = y[idx]
    zc = L[("clean", 0)]
    p_cal = co.softmax(zc[cal])
    cal_scores = 1.0 - p_cal[np.arange(len(cal)), y[cal]]
    q_hat = co.conformal_quantile(cal_scores, ALPHA)
    pmc_models = {}
    out = {m: {} for m in methods}
    # stream logits / probs per condition
    Z = np.stack([np.concatenate([zc[clean], L[k][shift]]) for k in conds])        # [C, T, K]
    P = co.softmax(Z).astype(np.float32)
    PT = P[:, np.arange(len(idx)), ys]                                             # [C, T]

    def record(name, k, cov, size):
        out[name][f"{k[0]}/s{k[1]}"] = metrics(cov, size)

    label_methods = {}
    if "static" in methods:
        label_methods["static"] = co.run_static(PT, q_hat)
    if "qtrack" in methods:
        label_methods["qtrack"] = co.run_qtrack(PT, q_hat, ALPHA, hp["qtrack"]["gamma"])
    if "aci" in methods:
        label_methods["aci"] = co.run_aci(PT, cal_scores, ALPHA, hp["aci"]["gamma"])
    if "dtaci" in methods:
        label_methods["dtaci"] = co.run_dtaci(PT, cal_scores, ALPHA, I=hp["dtaci"]["I"])
    for name, Q in label_methods.items():
        for ci, k in enumerate(conds):
            cov = co.covered(PT[ci], Q[ci])
            size = co.set_sizes(P[ci], Q[ci])
            record(name, k, cov, size)

    for ci, k in enumerate(conds):
        if "ecp1" in methods or "ecp2" in methods:
            for order in (1, 2):
                if f"ecp{order}" in methods:
                    q = co.ecp_thresholds(P[ci], q_hat, ALPHA, BATCH, order)
                    record(f"ecp{order}", k, co.covered(PT[ci], q), co.set_sizes(P[ci], q))
        if "pmc" in methods:
            key = (hp["pmc"]["window"], hp["pmc"]["margin"])
            if key not in pmc_models:
                pmc_models[key] = co.PMC(zc[cal], y[cal], ALPHA, margin=key[1], window=key[0])
            temps, thr, _ = pmc_models[key].run(Z[ci], BATCH)
            cov, size = co.pmc_eval(Z[ci], ys, temps, thr)
            record("pmc", k, cov, size)
        if "oracle" in methods:
            pc = co.softmax(L[k][cal])
            qo = co.conformal_quantile(1.0 - pc[np.arange(len(cal)), y[cal]], ALPHA)
            q = np.where(np.arange(len(idx)) < N_CLEAN, q_hat, qo)
            record("oracle", k, co.covered(PT[ci], q), co.set_sizes(P[ci], q))
        if eta_dir is not None:
            fn = os.path.join(eta_dir, f"{split}_seed{seed}_{k[0]}_s{k[1]}.npy")
            if not os.path.exists(fn):
                continue
            Ze = np.load(fn).astype(np.float32)
            Pe = co.softmax(Ze).astype(np.float32)
            pte = Pe[np.arange(len(idx)), ys]
            if "eta_static" in methods:
                record("eta_static", k, co.covered(pte, q_hat), co.set_sizes(Pe, q_hat))
            for order in (1, 2):
                if f"eacp{order}" in methods:
                    q = co.ecp_thresholds(Pe, q_hat, ALPHA, BATCH, order)
                    record(f"eacp{order}", k, co.covered(pte, q), co.set_sizes(Pe, q))
            if "pmc_eta" in methods:
                key = (hp["pmc"]["window"], hp["pmc"]["margin"])
                if key not in pmc_models:
                    pmc_models[key] = co.PMC(zc[cal], y[cal], ALPHA, margin=key[1], window=key[0])
                temps, thr, _ = pmc_models[key].run(Ze, BATCH)
                cov, size = co.pmc_eval(Ze, ys, temps, thr)
                record("pmc_eta", k, cov, size)
    return out, {"q_hat": q_hat}


def summarize(per_seed, conds):
    """Mean over conditions per seed, then mean/std over seeds; also per severity and per corruption."""
    seeds = sorted(per_seed)
    methods = per_seed[seeds[0]].keys()
    summ = {}
    for m in methods:
        keys = [f"{c}/s{s}" for c, s in conds if f"{c}/s{s}" in per_seed[seeds[0]][m]]
        if not keys:
            continue
        res = {"n_conditions": len(keys)}
        for metric in ["shift_coverage", "shift_set_size", "shift_first512_coverage", "clean_coverage", "clean_set_size"]:
            vals = [np.mean([per_seed[s][m][k][metric] for k in keys]) for s in seeds]
            res[metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                           "seeds": [float(v) for v in vals]}
        gaps = [np.mean([abs(per_seed[s][m][k]["shift_coverage"] - (1 - ALPHA)) for k in keys]) for s in seeds]
        res["mean_abs_coverage_gap"] = {"mean": float(np.mean(gaps)), "std": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0}
        worst = [min(per_seed[s][m][k]["shift_coverage"] for k in keys) for s in seeds]
        res["worst_condition_coverage"] = {"mean": float(np.mean(worst)), "seeds": worst}
        frac = [np.mean([per_seed[s][m][k]["shift_coverage"] >= 0.85 for k in keys]) for s in seeds]
        res["frac_conditions_cov_ge_0.85"] = float(np.mean(frac))
        rts = [per_seed[s][m][k]["recovery_steps"] for s in seeds for k in keys]
        rec = [r for r in rts if r is not None]
        res["recovery"] = {"frac_recovered": len(rec) / len(rts), "median_steps_if_recovered": float(np.median(rec)) if rec else None}
        sev = {}
        for sv in range(1, 6):
            kk = [k for k in keys if k.endswith(f"/s{sv}")]
            sev[sv] = {
                "shift_coverage": float(np.mean([per_seed[s][m][k]["shift_coverage"] for s in seeds for k in kk])),
                "shift_set_size": float(np.mean([per_seed[s][m][k]["shift_set_size"] for s in seeds for k in kk])),
            }
        res["per_severity"] = sev
        cor = {}
        for c in sorted({k.split("/")[0] for k in keys}):
            kk = [k for k in keys if k.startswith(c + "/")]
            cor[c] = {
                "shift_coverage": float(np.mean([per_seed[s][m][k]["shift_coverage"] for s in seeds for k in kk])),
                "shift_set_size": float(np.mean([per_seed[s][m][k]["shift_set_size"] for s in seeds for k in kk])),
            }
        res["per_corruption"] = cor
        summ[m] = res
    return summ


GRID = {
    "qtrack": [{"gamma": g} for g in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]],
    "aci": [{"gamma": g} for g in [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]],
    "dtaci": [{"I": i} for i in [50, 100, 200, 500, 1000]],
    "pmc": [{"window": w, "margin": m} for w in [64, 256, 1024] for m in [0.0, 0.01, 0.02, 0.03, 0.05]],
}


def tune(ckpt, seeds):
    L, y, conds = load_split(ckpt, "val")
    results = {}
    chosen = {}
    for method, grid in GRID.items():
        rows = []
        for cfg in grid:
            hp = {method: cfg}
            per_seed = {}
            for s in seeds:
                per_seed[s], _ = run_seed(L, y, conds, "val", s, hp, methods=[method])
            sm = summarize(per_seed, conds)[method]
            rows.append({"config": cfg, "shift_coverage": sm["shift_coverage"]["mean"],
                         "shift_set_size": sm["shift_set_size"]["mean"],
                         "worst_condition_coverage": sm["worst_condition_coverage"]["mean"],
                         "recovery": sm["recovery"]})
            print(f"[tune] {method} {cfg}: cov {rows[-1]['shift_coverage']:.4f} size {rows[-1]['shift_set_size']:.2f}", flush=True)
        feas = [r for r in rows if r["shift_coverage"] >= 0.89]
        pick = min(feas, key=lambda r: r["shift_set_size"]) if feas else max(rows, key=lambda r: r["shift_coverage"])
        chosen[method] = pick["config"]
        results[method] = rows
    return {"grid_results": results, "chosen": chosen, "rule": "min mean shifted set size s.t. mean shifted coverage >= 0.89 "
            "(else max coverage); val split, 4 ImageNet-C validation corruptions x 5 severities"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "test"], default="test")
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    if args.mode == "tune":
        res = tune(args.ckpt, args.seeds)
        write_json({"experiment": "bench_val_tuning", "tag": "MEASURED", "command": command_line(),
                    "environment": env_info(), "checkpoint": args.ckpt, "seeds": args.seeds, "alpha": ALPHA,
                    **res, "runtime_s": time.time() - t0}, f"results/food101c/bench_val_tuning{args.tag}.json")
        return
    with open(os.path.join(REPO, f"results/food101c/bench_val_tuning{args.tag}.json")) as f:
        hp = json.load(f)["chosen"]
    L, y, conds = load_split(args.ckpt, "test")
    eta_dir = os.path.join(data.cache_dir(), f"eta_{args.ckpt}")
    methods = ["static", "qtrack", "aci", "dtaci", "ecp1", "ecp2", "pmc", "oracle",
               "eta_static", "eacp1", "eacp2", "pmc_eta"]
    per_seed = {}
    for s in args.seeds:
        t1 = time.time()
        per_seed[s], info = run_seed(L, y, conds, "test", s, hp, eta_dir=eta_dir, methods=methods)
        print(f"[test] seed {s} done ({time.time()-t1:.0f}s)", flush=True)
    summ = summarize(per_seed, conds)
    for m, r in summ.items():
        print(f"{m:12s} n={r['n_conditions']:3d} cov {r['shift_coverage']['mean']:.4f}+-{r['shift_coverage']['std']:.4f} "
              f"size {r['shift_set_size']['mean']:.2f} gap {r['mean_abs_coverage_gap']['mean']:.4f} "
              f"s5cov {r['per_severity'][5]['shift_coverage']:.3f} s5size {r['per_severity'][5]['shift_set_size']:.2f}", flush=True)
    write_json({"experiment": "bench_test", "tag": "MEASURED", "command": command_line(), "environment": env_info(),
                "checkpoint": args.ckpt, "seeds": args.seeds, "alpha": ALPHA, "hyperparameters": hp,
                "protocol": __doc__, "stream": {"n_clean": N_CLEAN, "batch": BATCH, "recovery_window": RECOVERY_WINDOW},
                "summary": summ, "per_seed": {str(k): v for k, v in per_seed.items()},
                "runtime_s": time.time() - t0}, f"results/food101c/bench_test{args.tag}.json")


if __name__ == "__main__":
    main()
