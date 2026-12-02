"""
Full-model static INT8 deployment of the fine-tuned ResNet-50 (every conv, the
residual adds and the classifier quantized; BatchNorm folded), and its conformal
behaviour, measured on the instance CPU.

Quantization is standard post-training static quantization with PyTorch's FX
graph mode and the x86 backend (per-channel symmetric int8 weights, per-tensor
uint8 activations, histogram observers), calibrated on 1,024 clean val images.
It is deployment tooling, not the method under study; the method under study is
whether conformal thresholds (split CP and our label-free RTC) transfer from the
FP32 model to the INT8 model without recalibration on the device.

Measured:
  * serialized size (state_dict and TorchScript) FP32 vs INT8
  * CPU latency, batch 1, 1 thread and all threads: 30 warm-up + 300 timed runs,
    p50 / p95 / mean; batch-32 throughput
  * top-1 on the full official test split
  * split CP coverage / set size on the test split with (a) the INT8 model
    recalibrated on val and (b) the FP32 val threshold transferred unchanged;
    plus 100 random half/half splits of the test set (mean, sd)
  * Food-101-C streams (clean prefix + 1,024 shifted images per condition, stream
    seed s): split CP and RTC (fitted on FP32 val outputs) applied to INT8 logits
    without any recalibration, next to FP32 on the identical images

Usage: python -m src.food101c.int8 --ckpt ft_seed0 --seed 0
"""

import argparse
import io
import os
import pickle
import time

import numpy as np
import torch

from . import data
from . import labelfree as lf
from .common import command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS, corrupt
from .make_logits import BASE_SEED, load_batch, load_model
from .streams import stream_indices

ALPHA = 0.10
N_SHIFT_INT8 = int(os.environ.get("INT8_NSHIFT", "1024"))


def quantize(model_fp32, calib):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    ex = (calib[:1],)
    prepared = prepare_fx(model_fp32, get_default_qconfig_mapping("x86"), ex)
    with torch.no_grad():
        for i in range(0, len(calib), 64):
            prepared(calib[i:i + 64])
    return convert_fx(prepared).eval()


def sizes(model):
    b = io.BytesIO()
    torch.save(model.state_dict(), b)
    sd = b.tell()
    b2 = io.BytesIO()
    ts = torch.jit.trace(model, torch.randn(1, 3, 224, 224))
    torch.jit.save(ts, b2)
    return {"state_dict_MB": sd / 1e6, "torchscript_MB": b2.tell() / 1e6}, ts


def latency(fn, threads, bs=1, warm=30, runs=300):
    torch.set_num_threads(threads)
    x = torch.randn(bs, 3, 224, 224)
    with torch.no_grad():
        for _ in range(warm):
            fn(x)
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"threads": threads, "batch": bs, "runs": runs, "p50_ms": float(np.percentile(ts, 50)),
            "p95_ms": float(np.percentile(ts, 95)), "mean_ms": float(ts.mean()),
            "images_per_s": float(bs * 1000 / ts.mean())}


@torch.no_grad()
def run_logits(model_fp32_gpu, model_int8, arr, idx, name, sev, device, bs=64):
    """FP32 logits on the GPU (no autocast) and INT8 logits on the CPU for the same images."""
    fp, q = [], []
    for i in range(0, len(idx), bs):
        ii = idx[i:i + bs]
        x = load_batch(arr, ii, device)
        if sev > 0:
            x = corrupt(x, name, sev, ii, BASE_SEED)
        x = data.normalize(x)
        fp.append(model_fp32_gpu(x).float().cpu().numpy())
        q.append(model_int8(x.cpu()).numpy())
    return np.concatenate(fp), np.concatenate(q)


def split_stats(P, y, rng, n_rep=100):
    n = len(y)
    pt = P[np.arange(n), y]
    covs, szs = [], []
    for _ in range(n_rep):
        perm = rng.permutation(n)
        c, e = perm[:n // 2], perm[n // 2:]
        tau = lf.split_tau(pt[c], ALPHA)
        cov, size = lf.eval_sets(P[e], y[e], tau)
        covs.append(cov.mean())
        szs.append(size.mean())
    return covs, szs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda"
    nthreads = os.cpu_count()
    torch.set_num_threads(nthreads)
    val_arr, yv = data.build_cache("val")
    te_arr, yt = data.build_cache("test")
    fp_cpu = load_model(args.ckpt, "cpu").to(memory_format=torch.contiguous_format)
    fp_gpu = load_model(args.ckpt, device).to(memory_format=torch.contiguous_format)
    rng = np.random.default_rng(1234)
    cidx = rng.choice(len(yv), 1024, replace=False)
    calib = data.normalize(torch.from_numpy(np.ascontiguousarray(val_arr[np.sort(cidx)])).float() / 255.0)
    q = quantize(load_model(args.ckpt, "cpu").to(memory_format=torch.contiguous_format), calib)
    size_fp, fp_ts = sizes(fp_cpu)
    size_q, q_ts = sizes(q)
    lat = {"fp32": [latency(fp_ts, 1), latency(fp_ts, nthreads), latency(fp_ts, nthreads, bs=32, runs=30)],
           "int8": [latency(q_ts, 1), latency(q_ts, nthreads), latency(q_ts, nthreads, bs=32, runs=30)]}
    torch.set_num_threads(nthreads)
    print("[int8] sizes", size_fp, size_q, flush=True)
    print("[int8] latency", lat, flush=True)

    out = {"experiment": "int8_static_full_model", "tag": "MEASURED", "command": command_line(),
           "environment": env_info(), "checkpoint": args.ckpt, "seed": args.seed, "alpha": ALPHA,
           "cpu_threads": nthreads, "quantization": "FX graph mode static PTQ, x86 backend, default x86 qconfig "
           "mapping, 1,024 clean val images for calibration", "size": {"fp32": size_fp, "int8": size_q},
           "latency_cpu": lat}
    # clean val / test
    fv, qv = run_logits(fp_gpu, q_ts, val_arr, np.arange(len(yv)), "clean", 0, device)
    n_test = 2000 if os.environ.get("FOOD_PILOT", "0") == "1" else len(yt)
    if n_test < len(yt):
        yt = yt[:n_test]
    ft, qt = run_logits(fp_gpu, q_ts, te_arr, np.arange(n_test), "clean", 0, device)
    Pv_f, Pv_q, Pt_f, Pt_q = lf.softmax(fv), lf.softmax(qv), lf.softmax(ft), lf.softmax(qt)
    tau_f = lf.split_tau(Pv_f[np.arange(len(yv)), yv], ALPHA)
    tau_q = lf.split_tau(Pv_q[np.arange(len(yv)), yv], ALPHA)
    res = {"top1_test": {"fp32": float((ft.argmax(1) == yt).mean()), "int8": float((qt.argmax(1) == yt).mean())},
           "top1_agreement_test": float((ft.argmax(1) == qt.argmax(1)).mean()),
           "tau_val": {"fp32": tau_f, "int8": tau_q}}
    for name, P, tau in [("fp32", Pt_f, tau_f), ("int8_recalibrated", Pt_q, tau_q), ("int8_fp32_tau_transferred", Pt_q, tau_f)]:
        cov, size = lf.eval_sets(P, yt, tau)
        res[f"test_split_cp_{name}"] = {"coverage": float(cov.mean()), "set_size": float(size.mean())}
    r2 = np.random.default_rng(7)
    cf, sf = split_stats(Pt_f, yt, r2)
    r2 = np.random.default_rng(7)
    cq, sq = split_stats(Pt_q, yt, r2)
    res["test_100_half_splits"] = {"fp32_coverage_mean": float(np.mean(cf)), "fp32_coverage_sd": float(np.std(cf, ddof=1)),
                                   "int8_coverage_mean": float(np.mean(cq)), "int8_coverage_sd": float(np.std(cq, ddof=1)),
                                   "fp32_set_size_mean": float(np.mean(sf)), "int8_set_size_mean": float(np.mean(sq)),
                                   "paired_coverage_diff_mean": float(np.mean(np.array(cq) - np.array(cf))),
                                   "paired_coverage_diff_sd": float(np.std(np.array(cq) - np.array(cf), ddof=1))}
    out["clean"] = res
    print("[int8] clean", res, flush=True)
    # Food-101-C streams, no recalibration on the INT8 model
    pkl = os.path.join(data.cache_dir(), f"rtc_{args.ckpt}_seed{args.seed}.pkl")
    with open(pkl, "rb") as f:
        rtc = pickle.load(f)["rtc"]["src"]
    clean, shift = stream_indices("test", args.seed)
    clean = clean[clean < n_test]
    shift = shift[shift < n_test][:N_SHIFT_INT8]
    zc_f, zc_q = ft[clean], qt[clean]
    stream = {}
    for c in TEST_CORRUPTIONS:
        for s in range(1, 6):
            t1 = time.time()
            zf, zq = run_logits(fp_gpu, q_ts, te_arr, shift, c, s, device)
            ys = np.concatenate([yt[clean], yt[shift]])
            r = {}
            for name, z0, z1 in [("fp32", zc_f, zf), ("int8", zc_q, zq)]:
                P = lf.softmax(np.concatenate([z0, z1]))
                for m, tau in [("splitcp", np.full(len(ys), rtc.tau_D)), ("rtc", rtc.tau(P))]:
                    cov, size = lf.eval_sets(P, ys, tau)
                    r[f"{m}_{name}"] = {"coverage": float(cov[len(clean):].mean()),
                                        "set_size": float(size[len(clean):].mean())}
                r[f"top1_{name}"] = float((z1.argmax(1) == yt[shift]).mean())
            stream[f"{c}/s{s}"] = r
            print(f"[int8] {c} s{s} ({time.time()-t1:.0f}s) " + " ".join(
                f"{k}={v['coverage']:.3f}/{v['set_size']:.1f}" for k, v in r.items() if isinstance(v, dict)), flush=True)
    keys = list(stream)
    summ = {}
    for m in ["splitcp_fp32", "splitcp_int8", "rtc_fp32", "rtc_int8"]:
        summ[m] = {"mean_coverage": float(np.mean([stream[k][m]["coverage"] for k in keys])),
                   "mean_set_size": float(np.mean([stream[k][m]["set_size"] for k in keys])),
                   "min_coverage": float(np.min([stream[k][m]["coverage"] for k in keys]))}
    summ["top1_fp32"] = float(np.mean([stream[k]["top1_fp32"] for k in keys]))
    summ["top1_int8"] = float(np.mean([stream[k]["top1_int8"] for k in keys]))
    out["food101c_streams"] = {"n_shift_per_condition": int(len(shift)), "summary": summ, "per_condition": stream}
    out["runtime_s"] = time.time() - t0
    write_json(out, f"results/food101c/int8_{args.ckpt}_seed{args.seed}.json")


if __name__ == "__main__":
    main()
