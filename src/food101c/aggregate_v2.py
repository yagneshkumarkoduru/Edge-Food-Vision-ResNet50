"""
Aggregate the second campaign (protocol B, prior-art baselines, ViT, tuned INT8) over seeds.

Usage: python -m src.food101c.aggregate_v2 results/food101c
Writes results/food101c/aggregate_v2.json and prints the main table.
"""

import glob
import json
import os
import sys

import numpy as np

KEYS = ["mean_coverage", "mean_set_size", "min_coverage", "frac_cov_ge_0.85", "frac_cov_ge_0.88",
        "mean_abs_coverage_gap"]


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "seeds": v.tolist()}


def bench_group(d, prefix, sfx):
    files = sorted(f for f in glob.glob(os.path.join(d, f"bench_test_{prefix}_seed*_seed*{sfx}.json"))
                   if f.endswith(f"{sfx}.json") and (sfx or "_testpool" not in f and "_val_v2" not in f))
    runs = [json.load(open(f)) for f in files]
    if not runs:
        return None
    methods = sorted(set.intersection(*[set(r["summary"]) for r in runs]))
    out = {"files": [os.path.basename(f) for f in files], "seeds": [r["seed"] for r in runs],
           "tau_D": ms([r["tau_D"] for r in runs]), "methods": {}}
    for m in methods:
        dm = {k: ms([r["summary"][m][k] for r in runs]) for k in KEYS}
        dm["severity5"] = {"coverage": ms([r["summary"][m]["per_severity"]["5"]["coverage"] if "5" in r["summary"][m]["per_severity"]
                                           else r["summary"][m]["per_severity"][5]["coverage"] for r in runs]),
                           "set_size": ms([r["summary"][m]["per_severity"]["5"]["set_size"] if "5" in r["summary"][m]["per_severity"]
                                           else r["summary"][m]["per_severity"][5]["set_size"] for r in runs])}
        dm["per_corruption"] = {c: {"coverage": ms([r["summary"][m]["per_corruption"][c]["coverage"] for r in runs]),
                                    "set_size": ms([r["summary"][m]["per_corruption"][c]["set_size"] for r in runs])}
                                for c in runs[0]["summary"][m]["per_corruption"]}
        if all("oracle_matched" in r["summary"][m] for r in runs):
            dm["oracle_matched"] = {}
            for c in ("0.9", "0.93", "0.95"):
                v = [r["summary"][m]["oracle_matched"].get(f"set_size_at_{c}") for r in runs]
                dm["oracle_matched"][f"set_size_at_{c}"] = ms(v) if all(x is not None for x in v) else {"seeds": v}
        if all("clean_control" in r["summary"][m] for r in runs):
            dm["clean_control"] = {k: ms([r["summary"][m]["clean_control"][k] for r in runs]) for k in ["coverage", "set_size"]}
        out["methods"][m] = dm
    out["rtc_settings"] = [r.get("rtc_settings") for r in runs]
    return out


def main(d):
    agg = {"experiment": "food101c_aggregate_v2", "tag": "MEASURED", "groups": {}}
    for arch, prefix in [("resnet50", "ft"), ("vit_b_16", "ftvit")]:
        for proto, sfx in [("testpool", "_testpool"), ("testpool_ruleA", "_testpool_ruleA"), ("val_v2", "_val_v2")]:
            g = bench_group(d, prefix, sfx)
            if g:
                agg["groups"][f"{arch}/{proto}"] = g
    q = {}
    for f in sorted(glob.glob(os.path.join(d, "int8v2_*_testpool.json"))):
        x = json.load(open(f))
        q.setdefault(x["arch"], []).append(x)
    agg["int8_v2"] = {}
    for arch, X in q.items():
        e = {"n": len(X), "quantization": [x["quantization"] for x in X],
             "size_MB": {"fp32": ms([x["size"]["fp32"]["state_dict_MB"] for x in X]),
                         "int8": ms([x["size"]["int8"]["state_dict_MB"] for x in X])},
             "lat1_p50_ms": {"fp32": ms([x["latency_cpu"]["fp32"][0]["p50_ms"] for x in X]),
                             "int8": ms([x["latency_cpu"]["int8"][0]["p50_ms"] for x in X])},
             "lat_all_p50_ms": {"fp32": ms([x["latency_cpu"]["fp32"][1]["p50_ms"] for x in X]),
                                "int8": ms([x["latency_cpu"]["int8"][1]["p50_ms"] for x in X])},
             "thr32_img_s": {"fp32": ms([x["latency_cpu"]["fp32"][2]["images_per_s"] for x in X]),
                             "int8": ms([x["latency_cpu"]["int8"][2]["images_per_s"] for x in X])},
             "top1": {"fp32": ms([x["clean"]["top1_test"]["fp32"] for x in X]),
                      "int8": ms([x["clean"]["top1_test"]["int8"] for x in X])},
             "n_test_images": [x["clean"]["n_test_images"] for x in X],
             "split_cp": {k: {"coverage": ms([x["clean"][f"split_cp_{k}"]["coverage"] for x in X]),
                              "set_size": ms([x["clean"][f"split_cp_{k}"]["set_size"] for x in X])}
                          for k in ["fp32", "int8_recalibrated", "int8_fp32_tau_transferred"]},
             "half_splits": {k: ms([x["clean"]["test_100_half_splits"][k] for x in X])
                             for k in ["fp32_coverage_mean", "int8_coverage_mean", "paired_coverage_diff_mean",
                                       "paired_coverage_diff_sd"]},
             "streams": {m: {k: ms([x["food101c_streams"]["summary"][m][k] for x in X])
                             for k in ["mean_coverage", "mean_set_size", "min_coverage"]}
                         for m in ["splitcp_fp32", "splitcp_int8", "rtc_fp32", "rtc_int8"]}}
        if arch == "resnet50":
            e["tuning_chosen"] = [x["tuning"]["chosen"] for x in X]
            e["tuning_val_top1"] = [{k: v["val_top1"] for k, v in x["tuning"]["candidates"].items()} | {"fp32": x["tuning"]["fp32_val_top1"]} for x in X]
        agg["int8_v2"][arch] = e
    ft = sorted(glob.glob(os.path.join(d, "goal2_finetune_vit_seed*.json")))
    if ft:
        agg["vit_finetune"] = {"test_top1": ms([json.load(open(f))["run"]["test_top1"] for f in ft]),
                               "val_top1": ms([json.load(open(f))["run"]["val_top1"] for f in ft])}
    with open(os.path.join(d, "aggregate_v2.json"), "w") as f:
        json.dump(agg, f, indent=1)
    for gname, g in agg["groups"].items():
        print("==", gname, "tau_D", round(g["tau_D"]["mean"], 4))
        for m, v in g["methods"].items():
            print(f"  {m:14s} cov {v['mean_coverage']['mean']:.4f}+-{v['mean_coverage']['sd']:.4f} "
                  f"size {v['mean_set_size']['mean']:.2f}+-{v['mean_set_size']['sd']:.2f} "
                  f"min {v['min_coverage']['mean']:.3f} >=.88 {v['frac_cov_ge_0.88']['mean']:.2f} "
                  f"s5 {v['severity5']['coverage']['mean']:.3f}/{v['severity5']['set_size']['mean']:.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/food101c")
