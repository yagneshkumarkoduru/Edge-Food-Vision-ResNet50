"""
Aggregate per-seed Food-101-C results (bench_test_*.json, int8_*.json,
goal2_finetune_seed*.json) into mean +/- sd over seeds. Pure JSON arithmetic.

Usage: python -m src.food101c.aggregate results/food101c
"""

import glob
import json
import os
import sys

import numpy as np

KEYS = ["mean_coverage", "mean_set_size", "min_coverage", "frac_cov_ge_0.85", "frac_cov_ge_0.88",
        "mean_abs_coverage_gap", "mean_coverage_second_half"]


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "seeds": v.tolist()}


def main(d):
    files = sorted(glob.glob(os.path.join(d, "bench_test_ft_seed*_seed*.json")))
    runs = [json.load(open(f)) for f in files]
    out = {"experiment": "food101c_aggregate", "tag": "MEASURED", "files": [os.path.basename(f) for f in files],
           "seeds": [r["seed"] for r in runs], "methods": {}}
    methods = sorted(set.intersection(*[set(r["summary"]) for r in runs])) if runs else []
    for m in methods:
        d_m = {k: ms([r["summary"][m][k] for r in runs]) for k in KEYS}
        d_m["per_severity"] = {s: {"coverage": ms([r["summary"][m]["per_severity"][s]["coverage"] for r in runs]),
                                   "set_size": ms([r["summary"][m]["per_severity"][s]["set_size"] for r in runs])}
                               for s in runs[0]["summary"][m]["per_severity"]}
        d_m["per_corruption"] = {c: {"coverage": ms([r["summary"][m]["per_corruption"][c]["coverage"] for r in runs]),
                                     "set_size": ms([r["summary"][m]["per_corruption"][c]["set_size"] for r in runs])}
                                 for c in runs[0]["summary"][m]["per_corruption"]}
        if all("clean_control" in r["summary"][m] for r in runs):
            d_m["clean_control"] = {k: ms([r["summary"][m]["clean_control"][k] for r in runs])
                                    for k in ["coverage", "set_size"]}
        out["methods"][m] = d_m
    keyconds = ["contrast/s5", "gaussian_noise/s5", "motion_blur/s5", "brightness/s5"]
    out["eacp_paper_conditions"] = {
        k: {m: {"coverage": ms([r["per_condition"][k][m]["coverage"] for r in runs]),
                "set_size": ms([r["per_condition"][k][m]["set_size"] for r in runs])}
            for m in methods if all(m in r["per_condition"][k] for r in runs)}
        for k in keyconds if runs and all(k in r["per_condition"] for r in runs)}
    ft = sorted(glob.glob(os.path.join(d, "goal2_finetune_seed*.json")))
    if ft:
        out["finetune_test_top1"] = ms([json.load(open(f))["run"]["test_top1"] for f in ft])
        out["finetune_val_top1"] = ms([json.load(open(f))["run"]["val_top1"] for f in ft])
    q = sorted(glob.glob(os.path.join(d, "int8_ft_seed*_seed*.json")))
    if q:
        Q = [json.load(open(f)) for f in q]
        out["int8"] = {
            "state_dict_MB_fp32": ms([x["size"]["fp32"]["state_dict_MB"] for x in Q]),
            "state_dict_MB_int8": ms([x["size"]["int8"]["state_dict_MB"] for x in Q]),
            "top1_fp32": ms([x["clean"]["top1_test"]["fp32"] for x in Q]),
            "top1_int8": ms([x["clean"]["top1_test"]["int8"] for x in Q]),
            "lat_1thread_p50_fp32": ms([x["latency_cpu"]["fp32"][0]["p50_ms"] for x in Q]),
            "lat_1thread_p50_int8": ms([x["latency_cpu"]["int8"][0]["p50_ms"] for x in Q]),
            "lat_allthreads_p50_fp32": ms([x["latency_cpu"]["fp32"][1]["p50_ms"] for x in Q]),
            "lat_allthreads_p50_int8": ms([x["latency_cpu"]["int8"][1]["p50_ms"] for x in Q]),
            "split_cp_coverage_int8_transferred": ms([x["clean"]["test_split_cp_int8_fp32_tau_transferred"]["coverage"] for x in Q]),
            "split_cp_coverage_fp32": ms([x["clean"]["test_split_cp_fp32"]["coverage"] for x in Q]),
            "split_cp_set_size_int8_transferred": ms([x["clean"]["test_split_cp_int8_fp32_tau_transferred"]["set_size"] for x in Q]),
            "split_cp_set_size_fp32": ms([x["clean"]["test_split_cp_fp32"]["set_size"] for x in Q]),
            "streams": {m: {k: ms([x["food101c_streams"]["summary"][m][k] for x in Q])
                            for k in ["mean_coverage", "mean_set_size", "min_coverage"]}
                        for m in ["splitcp_fp32", "splitcp_int8", "rtc_fp32", "rtc_int8"]},
        }
    with open(os.path.join(d, "aggregate.json"), "w") as f:
        json.dump(out, f, indent=1)
    for m, v in out["methods"].items():
        print(f"{m:12s} cov {v['mean_coverage']['mean']:.4f}+-{v['mean_coverage']['sd']:.4f} "
              f"size {v['mean_set_size']['mean']:.2f}+-{v['mean_set_size']['sd']:.2f} "
              f"min {v['min_coverage']['mean']:.3f} >=.85 {v['frac_cov_ge_0.85']['mean']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/food101c")
