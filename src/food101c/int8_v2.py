"""
INT8 deployment, second campaign: per-layer tuned static INT8 for ResNet-50 and
dynamic INT8 for ViT-B/16, with conformal transfer under protocol B (calibration
on the clean test pool disjoint from every evaluation stream, see streams.py).

ResNet-50 tuning (every choice on val images only; the test split is touched once
with the chosen configuration):
  * candidates: the default x86 qconfig (7-bit activations, reduce_range=True), and
    8-bit activations (HistogramObserver reduce_range=False) with per-channel weights
  * per-unit sensitivity: for the better candidate, each of the 18 units (stem, 16
    bottleneck blocks, classifier) is kept in FP32 alone and the val top-1 recovered
    is measured; units are then kept FP32 greedily in order of sensitivity (k = 0..4)
  * selection rule: highest val top-1 among configurations whose batch-1 single-thread
    latency is at most 1.25x that of the default INT8 model
ViT-B/16: dynamic quantization of every nn.Linear that PyTorch can quantize
dynamically (MLP blocks and the head; the attention in/out projections of
nn.MultiheadAttention stay FP32), int8 weights, per-batch dynamic activations.

Usage: python -m src.food101c.int8_v2 --ckpt ft_seed0 --seed 0
"""

import argparse
import copy
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

from . import data
from . import labelfree as lf
from .common import arch_of, command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS
from .int8 import latency, run_logits, sizes, split_stats
from .make_logits import load_model
from .streams import calibration_pool, stream_indices

ALPHA = 0.10
PILOT = os.environ.get("FOOD_PILOT", "0") == "1"
N_SHIFT_INT8 = int(os.environ.get("INT8_NSHIFT", "1024"))


def units(model):
    """Module-name prefixes of the 18 ResNet-50 units."""
    u = ["conv1"]
    for li, layer in enumerate([model.layer1, model.layer2, model.layer3, model.layer4], 1):
        u += [f"layer{li}.{bi}" for bi in range(len(layer))]
    return u + ["fc"]


def qmapping(kind, skip=(), model=None):
    from torch.ao.quantization import QConfig, QConfigMapping, get_default_qconfig_mapping
    from torch.ao.quantization.observer import HistogramObserver, default_per_channel_weight_observer
    if kind == "default":
        m = get_default_qconfig_mapping("x86")
    else:
        qc = QConfig(activation=HistogramObserver.with_args(reduce_range=False),
                     weight=default_per_channel_weight_observer)
        m = get_default_qconfig_mapping("x86").set_global(qc)
    for name in skip:
        if name in ("conv1",):
            for n in ("conv1", "bn1", "relu", "maxpool"):
                m.set_module_name(n, None)
        else:
            m.set_module_name(name, None)
    return m


def build_q(ckpt, mapping, calib):
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    fp = load_model(ckpt, "cpu").to(memory_format=torch.contiguous_format)
    prepared = prepare_fx(fp, mapping, (calib[:1],))
    with torch.no_grad():
        for i in range(0, len(calib), 64):
            prepared(calib[i:i + 64])
    return convert_fx(prepared).eval()


@torch.no_grad()
def top1(model, X, y, bs=64):
    pred = []
    for i in range(0, len(X), bs):
        pred.append(model(X[i:i + bs]).argmax(1))
    return float((torch.cat(pred).numpy() == y).mean())


def load_norm(arr, idx):
    idx = np.sort(idx)
    return data.normalize(torch.from_numpy(np.ascontiguousarray(arr[idx])).float() / 255.0), idx


def tune_resnet(ckpt, val_arr, yv, nthreads):
    rng = np.random.default_rng(1234)
    perm = rng.permutation(len(yv))
    n_cal, n_ev = (256, 300) if PILOT else (1024, 2000)
    calib, _ = load_norm(val_arr, perm[:n_cal])
    Xv, iv = load_norm(val_arr, perm[n_cal:n_cal + n_ev])
    yev = yv[iv]
    torch.set_num_threads(nthreads)
    fp = load_model(ckpt, "cpu").to(memory_format=torch.contiguous_format).eval()
    log = {"fp32_val_top1": top1(fp, Xv, yev), "n_calibration": n_cal, "n_val_eval": n_ev, "candidates": {}}
    lat_ref = None
    for kind in ["default", "act8"]:
        q = build_q(ckpt, qmapping(kind), calib)
        ts = torch.jit.trace(q, torch.randn(1, 3, 224, 224))
        lt = latency(ts, 1, runs=60)["p50_ms"]
        lat_ref = lat_ref or lt
        log["candidates"][kind] = {"val_top1": top1(ts, Xv, yev), "lat1_p50_ms": lt, "skip": []}
        torch.set_num_threads(nthreads)
        print(f"[int8 tune] {kind}: val {log['candidates'][kind]['val_top1']:.4f} lat {lt:.1f} ms", flush=True)
    base = max(["default", "act8"], key=lambda k: log["candidates"][k]["val_top1"])
    sens = {}
    for u in units(fp):
        q = build_q(ckpt, qmapping(base, (u,)), calib)
        sens[u] = top1(q, Xv, yev)
        print(f"[int8 sens] {base} keep {u} FP32: val {sens[u]:.4f}", flush=True)
    log["sensitivity_base"] = base
    log["sensitivity"] = sens
    order = sorted(sens, key=lambda u: -sens[u])
    for k in range(1, 5):
        skip = order[:k]
        q = build_q(ckpt, qmapping(base, skip), calib)
        ts = torch.jit.trace(q, torch.randn(1, 3, 224, 224))
        lt = latency(ts, 1, runs=60)["p50_ms"]
        name = f"{base}_skip{k}"
        log["candidates"][name] = {"val_top1": top1(ts, Xv, yev), "lat1_p50_ms": lt, "skip": skip}
        torch.set_num_threads(nthreads)
        print(f"[int8 tune] {name} {skip}: val {log['candidates'][name]['val_top1']:.4f} lat {lt:.1f} ms", flush=True)
    ok = {k: v for k, v in log["candidates"].items() if v["lat1_p50_ms"] <= 1.25 * lat_ref}
    chosen = max(ok, key=lambda k: ok[k]["val_top1"])
    log["rule"] = "max val top-1 s.t. batch-1 single-thread p50 latency <= 1.25x default INT8"
    log["chosen"] = chosen
    spec = log["candidates"][chosen]
    kind = "default" if chosen == "default" else "act8" if chosen.startswith("act8") else "default"
    return (kind, spec["skip"]), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--protocol", default="testpool")
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda"
    nthreads = os.cpu_count()
    arch = arch_of(args.ckpt)
    val_arr, yv = data.build_cache("val")
    te_arr, yt = data.build_cache("test")
    fp_cpu = load_model(args.ckpt, "cpu").to(memory_format=torch.contiguous_format).eval()
    fp_gpu = load_model(args.ckpt, device).to(memory_format=torch.contiguous_format).eval()
    out = {"experiment": "int8_v2", "tag": "MEASURED", "command": command_line(), "environment": env_info(),
           "checkpoint": args.ckpt, "arch": arch, "seed": args.seed, "alpha": ALPHA, "cpu_threads": nthreads,
           "protocol": args.protocol}
    if arch == "resnet50":
        (kind, skip), tune_log = tune_resnet(args.ckpt, val_arr, yv, nthreads)
        rng = np.random.default_rng(1234)
        calib, _ = load_norm(val_arr, rng.permutation(len(yv))[:256 if PILOT else 1024])
        q = build_q(args.ckpt, qmapping(kind, skip), calib)
        out["tuning"] = tune_log
        out["quantization"] = f"FX static PTQ x86, activations {'8-bit' if kind == 'act8' else '7-bit (reduce_range)'}, " \
                              f"per-channel int8 weights, units kept FP32: {skip}"
    else:
        torch.backends.quantized.engine = "x86"
        q = torch.ao.quantization.quantize_dynamic(copy.deepcopy(fp_cpu), {nn.Linear}, dtype=torch.qint8).eval()
        out["quantization"] = "dynamic INT8 (torch.ao quantize_dynamic) on nn.Linear (MLP blocks and head); " \
                              "nn.MultiheadAttention projections stay FP32"
    torch.set_num_threads(nthreads)
    size_fp, fp_ts = sizes(fp_cpu)
    size_q, q_ts = sizes(q)
    out["size"] = {"fp32": size_fp, "int8": size_q}
    out["latency_cpu"] = {"fp32": [latency(fp_ts, 1), latency(fp_ts, nthreads), latency(fp_ts, nthreads, bs=32, runs=30)],
                          "int8": [latency(q_ts, 1), latency(q_ts, nthreads), latency(q_ts, nthreads, bs=32, runs=30)]}
    torch.set_num_threads(nthreads)
    print("[int8] sizes", out["size"], flush=True)
    print("[int8] latency p50 1-thread", out["latency_cpu"]["fp32"][0]["p50_ms"], out["latency_cpu"]["int8"][0]["p50_ms"],
          flush=True)

    # test images run through both models: all of them for ResNet-50; for ViT (slow on CPU) the
    # calibration pool plus 3,000 random other test images (fixed seed)
    pool_all = calibration_pool()
    if PILOT:
        test_idx = np.arange(2000)
    elif arch == "resnet50":
        test_idx = np.arange(len(yt))
    else:
        rest = np.setdiff1d(np.arange(len(yt)), pool_all)
        test_idx = np.sort(np.concatenate([pool_all, np.random.default_rng(99).choice(rest, 3000, replace=False)]))
    clean_s, shift_s = stream_indices("test", args.seed)
    test_idx = np.union1d(test_idx, clean_s)                 # stream clean prefix must be available
    pos = {int(i): j for j, i in enumerate(test_idx)}
    ft_, qt_ = run_logits(fp_gpu, q_ts, te_arr, test_idx, "clean", 0, device)
    ft = np.full((len(yt), ft_.shape[1]), np.nan, dtype=np.float32)
    qt = ft.copy()
    ft[test_idx], qt[test_idx] = ft_, qt_
    pool = np.intersect1d(pool_all, test_idx)
    evalset = np.setdiff1d(test_idx, pool_all)
    Pf, Pq = np.full_like(ft, np.nan), np.full_like(qt, np.nan)
    Pf[test_idx], Pq[test_idx] = lf.softmax(ft_), lf.softmax(qt_)
    tau_f = lf.split_tau(Pf[pool, yt[pool]], ALPHA)
    tau_q = lf.split_tau(Pq[pool, yt[pool]], ALPHA)
    del pos
    ti = test_idx
    res = {"n_test_images": int(len(ti)),
           "top1_test": {"fp32": float((ft[ti].argmax(1) == yt[ti]).mean()), "int8": float((qt[ti].argmax(1) == yt[ti]).mean())},
           "top1_agreement_test": float((ft[ti].argmax(1) == qt[ti].argmax(1)).mean()),
           "tau_pool": {"fp32": tau_f, "int8": tau_q},
           "note": "thresholds calibrated on the clean test pool, evaluated on the other test images"}
    for name, P, tau in [("fp32", Pf, tau_f), ("int8_recalibrated", Pq, tau_q), ("int8_fp32_tau_transferred", Pq, tau_f)]:
        cov, size = lf.eval_sets(P[evalset], yt[evalset], tau)
        res[f"split_cp_{name}"] = {"coverage": float(cov.mean()), "set_size": float(size.mean())}
    r2 = np.random.default_rng(7)
    cf, sf = split_stats(Pf[ti], yt[ti], r2)
    r2 = np.random.default_rng(7)
    cq, sq = split_stats(Pq[ti], yt[ti], r2)
    res["test_100_half_splits"] = {"fp32_coverage_mean": float(np.mean(cf)), "fp32_coverage_sd": float(np.std(cf, ddof=1)),
                                   "int8_coverage_mean": float(np.mean(cq)), "int8_coverage_sd": float(np.std(cq, ddof=1)),
                                   "fp32_set_size_mean": float(np.mean(sf)), "int8_set_size_mean": float(np.mean(sq)),
                                   "paired_coverage_diff_mean": float(np.mean(np.array(cq) - np.array(cf))),
                                   "paired_coverage_diff_sd": float(np.std(np.array(cq) - np.array(cf), ddof=1))}
    out["clean"] = res
    print("[int8] clean", res["top1_test"], res["split_cp_fp32"], res["split_cp_int8_fp32_tau_transferred"], flush=True)

    sfx = "" if args.protocol == "val" else "_" + args.protocol
    with open(os.path.join(data.cache_dir(), f"rtc_{args.ckpt}_seed{args.seed}{sfx}.pkl"), "rb") as f:
        rtc = pickle.load(f)["rtc"]["src"]
    clean = clean_s[np.isin(clean_s, test_idx)]
    n_sh = 256 if arch != "resnet50" else N_SHIFT_INT8
    shift = (shift_s[shift_s < 2000] if PILOT else shift_s)[:n_sh]
    sevs = [1, 3, 5] if arch != "resnet50" else [1, 2, 3, 4, 5]
    stream = {}
    for c in TEST_CORRUPTIONS:
        for s in sevs:
            zf, zq = run_logits(fp_gpu, q_ts, te_arr, shift, c, s, device)
            ys = np.concatenate([yt[clean], yt[shift]])
            r = {}
            for name, z0, z1 in [("fp32", ft[clean], zf), ("int8", qt[clean], zq)]:
                P = lf.softmax(np.concatenate([z0, z1]))
                for m, tau in [("splitcp", np.full(len(ys), rtc.tau_D)), ("rtc", rtc.tau(P))]:
                    cov, size = lf.eval_sets(P, ys, tau)
                    r[f"{m}_{name}"] = {"coverage": float(cov[len(clean):].mean()),
                                        "set_size": float(size[len(clean):].mean())}
                r[f"top1_{name}"] = float((z1.argmax(1) == yt[shift]).mean())
            stream[f"{c}/s{s}"] = r
            print(f"[int8] {c} s{s} " + " ".join(f"{k}={v['coverage']:.3f}/{v['set_size']:.1f}"
                                                 for k, v in r.items() if isinstance(v, dict)), flush=True)
    keys = list(stream)
    summ = {m: {"mean_coverage": float(np.mean([stream[k][m]["coverage"] for k in keys])),
                "mean_set_size": float(np.mean([stream[k][m]["set_size"] for k in keys])),
                "min_coverage": float(np.min([stream[k][m]["coverage"] for k in keys]))}
            for m in ["splitcp_fp32", "splitcp_int8", "rtc_fp32", "rtc_int8"]}
    summ["top1_fp32"] = float(np.mean([stream[k]["top1_fp32"] for k in keys]))
    summ["top1_int8"] = float(np.mean([stream[k]["top1_int8"] for k in keys]))
    out["food101c_streams"] = {"n_shift_per_condition": int(len(shift)), "summary": summ, "per_condition": stream}
    out["runtime_s"] = time.time() - t0
    write_json(out, f"results/food101c/int8v2_{args.ckpt}_seed{args.seed}{sfx}.json")


if __name__ == "__main__":
    main()
