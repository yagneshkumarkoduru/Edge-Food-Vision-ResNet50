"""
Per-condition operating curves for every method (CPU only, stored logits), and the
matched-coverage comparison built from them. Written 2026-12-21.

bench.summarize averages each method's curve over the 75 conditions and then matches
MEAN coverage. Matching mean coverage lets a method trade under-coverage on hard
conditions for over-coverage on easy ones: on ETA logits a constant threshold moved
down until the 75-condition mean reaches 0.90 has smaller sets than the per-condition
oracle. Mean-coverage matching therefore cannot compare methods whose purpose is to
hold coverage on every condition.

This script keeps the per-condition curves. For a method with thresholds tau_t, the
family tau_t(d) = sigmoid(logit(tau_t) + d), d in labelfree.DELTAS (-3 to 3, step 0.1),
gives per condition c a coverage cov_c(d) and mean set size size_c(d). For a target
fraction f of conditions, the matched operating point is the largest d (smallest sets)
with   #{c : cov_c(d) >= 1 - alpha} >= f * 75,   and the reported number is the mean of
size_c(d) over conditions at that d. f = 1 is matched worst-condition coverage,
f = 0.9 is matched 10th-percentile coverage. d is chosen with test labels, so this is
an efficiency comparison of the threshold shapes, not a deployable result.

Usage:
  FOOD101_CACHE=<dir> RESULTS_ROOT=<out> python -m src.food101c.curves_cpu --ckpt ft_seed0 --seed 0 --protocol testpool
writes results/food101c/curves_<ckpt>_seed<s>_<protocol>.npz (curves) and .json (matched table).
"""

import argparse
import json
import os
import pickle

import numpy as np

from .rescore_cpu import ensure_labels, install_stubs

FRACS = (1.0, 0.95, 0.9)


def matched(cov, size, frac, target=0.9):
    """cov, size: [n_cond, n_delta]. Returns (delta index, mean size) at the largest delta whose
    count of conditions with cov >= target is >= frac * n_cond, or (None, None)."""
    n = cov.shape[0]
    ok = (cov >= target).sum(0) >= int(np.ceil(frac * n - 1e-9))
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return None, None
    j = int(idx.max())
    return j, float(size[:, j].mean())


def main():
    install_stubs()
    ensure_labels()
    from . import bench
    from . import data
    from . import labelfree as lf
    from .common import env_info

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="testpool")
    args = ap.parse_args()
    fit, _ = bench.PROTOCOLS[args.protocol]
    sfx = "_" + args.protocol
    st = bench.Store(args.ckpt, args.seed)
    cal = st.calibration(fit)
    tau_D = lf.split_tau(cal[2], bench.ALPHA)
    t_atc = lf.atc_threshold(cal[0], cal[1])
    with open(os.path.join(data.cache_dir(), f"rtc_{args.ckpt}_seed{args.seed}{sfx}.pkl"), "rb") as f:
        tuned = pickle.load(f)
    res = bench.run_test(st, tau_D, t_atc, cal, tuned["rtc"], tuned["feedback"], tuned.get("extras", {}))
    keys = [k for k in res if not k.startswith("clean/")]
    methods = sorted(set.intersection(*[set(res[k]["_curve"]) for k in keys]))
    C = np.array([[res[k]["_curve"][m] for k in keys] for m in methods], dtype=np.float32)  # [M, cond, delta, 2]
    out_dir = os.path.join(os.environ.get("RESULTS_ROOT", "."), "results", "food101c")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"curves_{args.ckpt}_seed{args.seed}{sfx}"
    np.savez_compressed(os.path.join(out_dir, stem + ".npz"), curves=C, methods=np.array(methods),
                        conditions=np.array(keys), deltas=lf.DELTAS)
    table = {}
    i0 = int(np.argmin(np.abs(lf.DELTAS)))
    for mi, m in enumerate(methods):
        cov, size = C[mi, :, :, 0].astype(float), C[mi, :, :, 1].astype(float)
        row = {"own_point": {"mean_coverage": float(cov[:, i0].mean()), "mean_set_size": float(size[:, i0].mean()),
                             "min_coverage": float(cov[:, i0].min())}}
        for fr in FRACS:
            j, s = matched(cov, size, fr)
            row[f"frac{fr}"] = {"delta": None if j is None else float(lf.DELTAS[j]), "mean_set_size": s,
                                "mean_coverage": None if j is None else float(cov[:, j].mean())}
        mc = cov.mean(0)
        row["mean_cov_0.90"] = lf.size_at_coverage(np.stack([mc, size.mean(0)], 1), 0.90)
        table[m] = row
        print(f"{m:16s} own {row['own_point']['mean_coverage']:.3f}/{row['own_point']['mean_set_size']:.2f} "
              + " ".join(f"f{fr}:{row[f'frac{fr}']['mean_set_size'] if row[f'frac{fr}']['mean_set_size'] is None else round(row[f'frac{fr}']['mean_set_size'], 2)}"
                         for fr in FRACS) + f" meancov.90:{row['mean_cov_0.90']}", flush=True)
    with open(os.path.join(out_dir, stem + ".json"), "w") as f:
        json.dump({"experiment": "matched_coverage_curves", "tag": "MEASURED (operating point chosen with test labels; "
                   "efficiency comparison only)", "environment": env_info(), "checkpoint": args.ckpt, "seed": args.seed,
                   "protocol_name": args.protocol, "tau_D": tau_D, "rule": __doc__, "conditions": keys,
                   "deltas": lf.DELTAS.tolist(), "table": table}, f, indent=1)


if __name__ == "__main__":
    main()
