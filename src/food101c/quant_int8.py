"""
Goal 3: full-model INT8 post-training quantization of the fine-tuned ResNet-50
(weights AND activations, every conv, residual add, pooling and the classifier),
with split-conformal coverage measured over 100 random calibration/test splits.

What is in-house (the method):
  * BatchNorm folding into conv weights/bias
  * per-output-channel symmetric weight quantization (int8, [-127, 127]);
    optional 4-bit weights with per-channel MSE-optimal clipping (W4A8 ablation)
  * per-tensor asymmetric uint8 activation quantization at every tensor that the
    INT8 kernel graph materializes (input, each conv output, each residual-add
    output, the logits), with range calibration by min/max, percentile or
    MSE-optimal clipping, chosen on the held-out val split
  * a fake-quant reference forward (integer grid simulated in fp32 on the GPU)
  * construction of the INT8 kernel graph from those exact integer weights,
    scales and zero points

What is tooling (justified): the CPU INT8 kernels. Measuring latency needs real
int8 GEMM/conv kernels; writing x86 VNNI kernels is out of scope. We call
PyTorch's quantized operators (torch.ao.nn.quantized Conv2d / Linear,
quantized.add_relu) as an execution engine only: no PyTorch observer, qconfig,
prepare/convert, or fusion pass is used, every scale and integer weight comes
from the in-house code above, and the kernel outputs are checked against the
in-house fake-quant forward (top-1 agreement and logit error are reported).

Usage: python -m src.food101c.quant_int8 --ckpt ft_seed0
"""

import argparse
import copy
import io
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import conformal_online as co
from . import data
from .common import GpuLock, command_line, env_info, resnet50, write_json

ALPHA = 0.10


# ----------------------------------------------------------------------------
# folding and quantization primitives
# ----------------------------------------------------------------------------

def fold_bn(conv, bn):
    w = conv.weight.detach().double()
    b = torch.zeros(w.shape[0], dtype=torch.float64) if conv.bias is None else conv.bias.detach().double()
    g = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    wf = w * g.view(-1, 1, 1, 1)
    bf = (b - bn.running_mean.double()) * g + bn.bias.detach().double()
    return wf.float(), bf.float()


def folded_graph(model):
    """List-based description of the BN-folded ResNet-50."""
    m = model.cpu().eval()
    G = {"stem": fold_bn(m.conv1, m.bn1), "blocks": []}
    for layer in [m.layer1, m.layer2, m.layer3, m.layer4]:
        for blk in layer:
            d = {"c1": fold_bn(blk.conv1, blk.bn1), "c2": fold_bn(blk.conv2, blk.bn2), "c3": fold_bn(blk.conv3, blk.bn3),
                 "stride": blk.conv2.stride[0]}
            d["ds"] = fold_bn(blk.downsample[0], blk.downsample[1]) if blk.downsample is not None else None
            G["blocks"].append(d)
    G["fc"] = (m.fc.weight.detach().float().clone(), m.fc.bias.detach().float().clone())
    return G


def quant_weight_per_channel(w, bits=8, mse=False):
    """Symmetric per-output-channel; returns (int weights as float tensor, scales)."""
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    amax = flat.abs().amax(1).clamp_min(1e-12)
    if mse:
        best = torch.full_like(amax, float("inf"))
        best_a = amax.clone()
        for r in torch.linspace(0.3, 1.0, 71):
            a = amax * r
            s = (a / qmax).view(-1, 1)
            err = ((torch.clamp(torch.round(flat / s), -qmax, qmax) * s - flat) ** 2).sum(1)
            better = err < best
            best = torch.where(better, err, best)
            best_a = torch.where(better, a, best_a)
        amax = best_a
    s = amax / qmax
    q = torch.clamp(torch.round(flat / s.view(-1, 1)), -qmax, qmax).reshape(w.shape)
    return q, s


def act_qparams(lo, hi):
    """uint8 asymmetric qparams covering [min(lo,0), max(hi,0)]."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    s = max((hi - lo) / 255.0, 1e-8)
    zp = int(np.clip(round(-lo / s), 0, 255))
    return s, zp


def fq(x, s, zp):
    return (torch.clamp(torch.round(x / s) + zp, 0, 255) - zp) * s


# ----------------------------------------------------------------------------
# reference forward (fp32 folded) with optional fake quantization / collection
# ----------------------------------------------------------------------------

class QSim:
    """Holds folded params, quantized weights, activation qparams; runs on any device."""

    def __init__(self, G, device, wbits=8, wmse=False):
        self.device = device
        self.G = G
        self.W = {}
        self.wq = {}

        def prep(name, wb):
            w, b = wb
            q, s = quant_weight_per_channel(w, wbits, wmse)
            self.W[name] = (w.to(device), b.to(device))
            self.wq[name] = (q.to(device), s.to(device), b.to(device))

        prep("stem", G["stem"])
        for i, d in enumerate(G["blocks"]):
            for k in ["c1", "c2", "c3"]:
                prep(f"b{i}.{k}", d[k])
            if d["ds"] is not None:
                prep(f"b{i}.ds", d["ds"])
        prep("fc", G["fc"])
        self.A = {}          # activation qparams name -> (s, zp)
        self.collect = None  # name -> list of sampled values

    def _act(self, name, x, quant):
        if self.collect is not None:
            v = x.detach().flatten()
            idx = torch.randint(0, v.numel(), (min(v.numel(), 200_000),), device=v.device)
            self.collect.setdefault(name, []).append(v[idx].float().cpu())
            self.collect.setdefault(name + "#minmax", []).append(torch.stack([v.min(), v.max()]).float().cpu())
        if quant and name in self.A:
            s, zp = self.A[name]
            return fq(x, s, zp)
        return x

    def _conv(self, name, x, stride, pad, quant):
        if quant:
            q, s, b = self.wq[name]
            sin = self._in_scale
            bq = torch.round(b / (sin * s)) * (sin * s)      # int32 bias at scale s_in * s_w
            w = q * s.view(-1, 1, 1, 1) if q.ndim == 4 else q * s.view(-1, 1)
        else:
            w, bq = self.W[name]
        if w.ndim == 2:
            return F.linear(x, w, bq)
        return F.conv2d(x, w, bq, stride=stride, padding=pad)

    def forward(self, x, quant=False, fp32_logits=False):
        """x: normalized float input on self.device."""
        x = self._act("input", x, quant)
        self._in_scale = self.A["input"][0] if quant else None
        x = F.relu(self._conv("stem", x, 2, 3, quant))
        x = self._act("stem", x, quant)
        x = F.max_pool2d(x, 3, 2, 1)
        cur = "stem"
        for i, d in enumerate(self.G["blocks"]):
            idn = x
            in_name = cur
            self._in_scale = self.A[in_name][0] if quant else None
            y = F.relu(self._conv(f"b{i}.c1", x, 1, 0, quant))
            y = self._act(f"b{i}.c1", y, quant)
            self._in_scale = self.A[f"b{i}.c1"][0] if quant else None
            y = F.relu(self._conv(f"b{i}.c2", y, d["stride"], 1, quant))
            y = self._act(f"b{i}.c2", y, quant)
            self._in_scale = self.A[f"b{i}.c2"][0] if quant else None
            y = self._conv(f"b{i}.c3", y, 1, 0, quant)
            y = self._act(f"b{i}.c3", y, quant)
            if d["ds"] is not None:
                self._in_scale = self.A[in_name][0] if quant else None
                idn = self._conv(f"b{i}.ds", x, d["stride"], 0, quant)
                idn = self._act(f"b{i}.ds", idn, quant)
            x = F.relu(y + idn)
            x = self._act(f"b{i}.out", x, quant)
            cur = f"b{i}.out"
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        if quant:
            s, zp = self.A[cur]
            x = fq(x, s, zp)            # quantized avg-pool keeps the input qparams
            self._in_scale = s
        x = self._conv("fc", x, None, None, quant)
        if not fp32_logits:
            x = self._act("fc", x, quant)
        return x

    def calibrate(self, batches, method="minmax", pct=99.99):
        self.collect = {}
        with torch.no_grad():
            for x in batches:
                self.forward(x, quant=False)
        col, self.collect = self.collect, None
        names = [k for k in col if not k.endswith("#minmax")]
        for n in names:
            v = torch.cat(col[n]).numpy()
            if len(v) > 400_000:
                v = v[np.random.default_rng(0).choice(len(v), 400_000, replace=False)]
            mm = torch.stack(col[n + "#minmax"]).numpy()
            lo, hi = mm[:, 0].min(), mm[:, 1].max()
            if method == "percentile":
                lo, hi = np.percentile(v, 100 - pct) if lo < 0 else 0.0, np.percentile(v, pct)
            elif method == "mse":
                lo, hi = _mse_range(v, lo, hi)
            self.A[n] = act_qparams(lo, hi)
        return self.A


def _mse_range(v, lo, hi):
    """Pick a clipped range [r*lo, r*hi] minimizing uint8 quantization MSE on samples v."""
    best, br = np.inf, 1.0
    t = torch.tensor(v)
    for r in np.linspace(0.2, 1.0, 81):
        s, zp = act_qparams(lo * r, hi * r)
        err = float(((fq(t, s, zp) - t) ** 2).mean())
        if err < best:
            best, br = err, r
    return lo * br, hi * br


# ----------------------------------------------------------------------------
# INT8 kernel graph built from the in-house parameters (execution engine only)
# ----------------------------------------------------------------------------

class KernelResNet(nn.Module):
    def __init__(self, sim):
        super().__init__()
        import torch.ao.nn.quantized as nnq
        import torch.ao.nn.intrinsic.quantized as nniq
        self.A = dict(sim.A)
        self.blocks_meta = []

        def mk(name, cin, cout, k, stride, pad, relu, out_name):
            q, s, b = [t.cpu() for t in sim.wq[name]]
            cls = nniq.ConvReLU2d if relu else nnq.Conv2d
            m = cls(cin, cout, k, stride=stride, padding=pad)
            wq = torch.quantize_per_channel(q * s.view(-1, 1, 1, 1), s.double(), torch.zeros(len(s), dtype=torch.long), 0, torch.qint8)
            m.set_weight_bias(wq, b)
            m.scale, m.zero_point = float(self.A[out_name][0]), int(self.A[out_name][1])
            return m

        self.stem = mk("stem", 3, 64, 7, 2, 3, True, "stem")
        self.convs = nn.ModuleDict()
        for i, d in enumerate(sim.G["blocks"]):
            w1, w2, w3 = d["c1"][0], d["c2"][0], d["c3"][0]
            self.convs[f"b{i}_c1"] = mk(f"b{i}.c1", w1.shape[1], w1.shape[0], 1, 1, 0, True, f"b{i}.c1")
            self.convs[f"b{i}_c2"] = mk(f"b{i}.c2", w2.shape[1], w2.shape[0], 3, d["stride"], 1, True, f"b{i}.c2")
            self.convs[f"b{i}_c3"] = mk(f"b{i}.c3", w3.shape[1], w3.shape[0], 1, 1, 0, False, f"b{i}.c3")
            if d["ds"] is not None:
                wd = d["ds"][0]
                self.convs[f"b{i}_ds"] = mk(f"b{i}.ds", wd.shape[1], wd.shape[0], 1, d["stride"], 0, False, f"b{i}.ds")
            self.blocks_meta.append(d["ds"] is not None)
        q, s, b = [t.cpu() for t in sim.wq["fc"]]
        self.fc = nnq.Linear(2048, 101)
        self.fc.set_weight_bias(torch.quantize_per_channel(q * s.view(-1, 1), s.double(), torch.zeros(len(s), dtype=torch.long), 0, torch.qint8), b)
        self.fc.scale, self.fc.zero_point = float(self.A["fc"][0]), int(self.A["fc"][1])

    def forward(self, x):
        s, zp = self.A["input"]
        x = torch.quantize_per_tensor(x, float(s), int(zp), torch.quint8)
        x = self.stem(x)
        x = F.max_pool2d(x, 3, 2, 1)
        for i, has_ds in enumerate(self.blocks_meta):
            idn = x
            y = self.convs[f"b{i}_c1"](x)
            y = self.convs[f"b{i}_c2"](y)
            y = self.convs[f"b{i}_c3"](y)
            if has_ds:
                idn = self.convs[f"b{i}_ds"](x)
            so, zo = self.A[f"b{i}.out"]
            x = torch.ops.quantized.add_relu(y, idn, float(so), int(zo))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        x = self.fc(x)
        return x.dequantize()


def state_bytes(module):
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return buf.getbuffer().nbytes


def bench_cpu(fn, x, warm=10, runs=60):
    with torch.inference_mode():
        for _ in range(warm):
            fn(x)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90)), "mean_ms": float(np.mean(ts))}


# ----------------------------------------------------------------------------
# conformal analysis over random splits
# ----------------------------------------------------------------------------

def conformal_splits(logits_by_model, y, n_splits=100, n_cal=5000, ref="fp32"):
    P = {k: co.softmax(v) for k, v in logits_by_model.items()}
    out = {k: {"coverage": [], "set_size": [], "transfer_coverage": [], "transfer_set_size": [], "q_hat": []} for k in P}
    K = P[ref].shape[1]
    cls_cov = {k: np.zeros(K) for k in P}
    cls_n = np.zeros(K)
    for sp in range(n_splits):
        perm = np.random.default_rng(50_000 + sp).permutation(len(y))
        cal, te = perm[:n_cal], perm[n_cal:]
        qref = co.conformal_quantile(1 - P[ref][cal, y[cal]], ALPHA)
        for k, p in P.items():
            q = co.conformal_quantile(1 - p[cal, y[cal]], ALPHA)
            cov = co.covered(p[te, y[te]], q)
            out[k]["coverage"].append(float(cov.mean()))
            out[k]["set_size"].append(float(co.set_sizes(p[te], q).mean()))
            out[k]["q_hat"].append(q)
            tc = co.covered(p[te, y[te]], qref)
            out[k]["transfer_coverage"].append(float(tc.mean()))
            out[k]["transfer_set_size"].append(float(co.set_sizes(p[te], qref).mean()))
            np.add.at(cls_cov[k], y[te], cov.astype(np.float64))
        np.add.at(cls_n, y[te], 1.0)
    summ = {}
    for k in P:
        cc = cls_cov[k] / cls_n
        summ[k] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for m, v in out[k].items()}
        summ[k]["class_conditional"] = {"min": float(cc.min()), "p5": float(np.percentile(cc, 5)),
                                        "frac_classes_below_0.85": float((cc < 0.85).mean()),
                                        "std_across_classes": float(cc.std())}
        summ[k]["top1"] = float((P[k].argmax(1) == y).mean())
    for k in P:
        if k != ref:
            summ[k]["set_size_inflation_pct_vs_ref"] = 100.0 * (summ[k]["set_size"]["mean"] / summ[ref]["set_size"]["mean"] - 1)
            summ[k]["coverage_delta_pp_vs_ref"] = 100.0 * (summ[k]["coverage"]["mean"] - summ[ref]["coverage"]["mean"])
            # paired per-split coverage difference
            d = np.array(out[k]["coverage"]) - np.array(out[ref]["coverage"])
            summ[k]["paired_coverage_diff_pp"] = {"mean": float(100 * d.mean()), "std": float(100 * d.std(ddof=1))}
    return summ


def batches_from(arr, idx, device, bs=128):
    for i in range(0, len(idx), bs):
        ii = np.sort(idx[i:i + bs])
        x = torch.from_numpy(np.ascontiguousarray(arr[ii])).to(device).float() / 255.0
        yield data.normalize(x)


@torch.no_grad()
def sim_logits(sim, arr, device, quant, fp32_logits=False, bs=128):
    out = []
    for i in range(0, arr.shape[0], bs):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(device).float() / 255.0
        out.append(sim.forward(data.normalize(x), quant=quant, fp32_logits=fp32_logits).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--n-calib", type=int, default=1024)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    args = ap.parse_args()
    t0 = time.time()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda"
    model = resnet50(None)
    model.load_state_dict(torch.load(os.path.join(data.cache_dir(), args.ckpt + ".pt"), map_location="cpu"))
    model.eval()
    G = folded_graph(copy.deepcopy(model))
    sp = data.splits()
    val_arr, val_y = data.build_cache("val")
    te_arr, te_y = data.build_cache("test")
    # calibration images: decoded from train_sub (never val/test)
    rng = np.random.default_rng(7)
    cal_files = [sp["train_sub"][0][i] for i in rng.choice(len(sp["train_sub"][0]), args.n_calib, replace=False)]
    cal_imgs = np.stack([data.load_eval_image(f) for f in cal_files])

    res = {"val": {}, "configs": {}}
    with GpuLock():
        sim8 = QSim(G, device, 8, False)
        val_fp = sim_logits(sim8, val_arr, device, quant=False)
        res["val"]["fp32_top1"] = float((val_fp.argmax(1) == val_y).mean())
        choices = {}
        for method in ["minmax", "percentile", "mse"]:
            sim8.A = {}
            sim8.calibrate(batches_from(cal_imgs, np.arange(len(cal_imgs)), device), method=method)
            lv = sim_logits(sim8, val_arr, device, quant=True)
            a = float((lv.argmax(1) == val_y).mean())
            agree = float((lv.argmax(1) == val_fp.argmax(1)).mean())
            choices[method] = {"val_top1": a, "val_top1_agreement_with_fp32": agree, "A": dict(sim8.A)}
            print(f"[int8] calib {method}: val top1 {a*100:.2f}% (fp32 {res['val']['fp32_top1']*100:.2f}%), agreement {agree*100:.2f}%", flush=True)
        best = max(choices, key=lambda k: choices[k]["val_top1"])
        res["val"]["calibration_choice"] = {k: {kk: vv for kk, vv in v.items() if kk != "A"} for k, v in choices.items()}
        res["val"]["chosen"] = best
        sim8.A = choices[best]["A"]
        # W4A8 ablation (MSE-clipped 4-bit weights, same activation ranges)
        sim4 = QSim(G, device, 4, True)
        sim4.A = dict(sim8.A)
        lv4 = sim_logits(sim4, val_arr, device, quant=True)
        res["val"]["w4a8_val_top1"] = float((lv4.argmax(1) == val_y).mean())
        # ---- test: touched once per final model ----
        L = {"fp32": sim_logits(sim8, te_arr, device, quant=False),
             "int8_fakequant": sim_logits(sim8, te_arr, device, quant=True),
             "int8_fakequant_fp32logits": sim_logits(sim8, te_arr, device, quant=True, fp32_logits=True),
             "w4a8_fakequant": sim_logits(sim4, te_arr, device, quant=True)}
    # ---- INT8 kernel execution on CPU ----
    engines = torch.backends.quantized.supported_engines
    engine = "x86" if "x86" in engines else ("fbgemm" if "fbgemm" in engines else "onednn")
    torch.backends.quantized.engine = engine
    sim_cpu = QSim(G, "cpu", 8, False)
    sim_cpu.A = dict(sim8.A)
    kmodel = KernelResNet(sim_cpu).eval()
    torch.set_num_threads(8)
    kl = []
    with torch.inference_mode():
        for i in range(0, te_arr.shape[0], 64):
            x = torch.from_numpy(np.ascontiguousarray(te_arr[i:i + 64])).float() / 255.0
            kl.append(kmodel(data.normalize(x)))
            if i % 6400 == 0:
                print(f"[kernel] {i}/{te_arr.shape[0]}", flush=True)
    L["int8_kernel"] = torch.cat(kl).numpy()
    agree = {
        "kernel_vs_fakequant_top1_agreement": float((L["int8_kernel"].argmax(1) == L["int8_fakequant"].argmax(1)).mean()),
        "kernel_vs_fakequant_max_abs_logit_diff": float(np.abs(L["int8_kernel"] - L["int8_fakequant"]).max()),
        "kernel_vs_fakequant_mean_abs_logit_diff": float(np.abs(L["int8_kernel"] - L["int8_fakequant"]).mean()),
        "kernel_vs_fp32_top1_agreement": float((L["int8_kernel"].argmax(1) == L["fp32"].argmax(1)).mean()),
    }
    print(f"[kernel] {agree}", flush=True)
    conf = conformal_splits(L, te_y)
    for k, v in conf.items():
        print(f"[conformal] {k}: top1 {v['top1']*100:.2f}% cov {v['coverage']['mean']*100:.2f}+-{v['coverage']['std']*100:.2f} "
              f"size {v['set_size']['mean']:.3f} transfer cov {v['transfer_coverage']['mean']*100:.2f}", flush=True)
    # ---- size and latency ----
    fp_model = model.cpu().eval()
    fp_folded = QSim(G, "cpu", 8, False)
    sizes = {"fp32_state_dict_bytes": state_bytes(fp_model), "int8_state_dict_bytes": state_bytes(kmodel)}
    sizes["reduction_pct"] = 100 * (1 - sizes["int8_state_dict_bytes"] / sizes["fp32_state_dict_bytes"])
    lat = {}
    x1 = data.normalize(torch.from_numpy(np.ascontiguousarray(te_arr[:1])).float() / 255.0)
    for th in args.threads:
        torch.set_num_threads(th)
        lat[f"threads{th}"] = {
            "fp32_torchvision_eager": bench_cpu(fp_model, x1),
            "fp32_bn_folded": bench_cpu(lambda x: fp_folded.forward(x, quant=False), x1),
            "int8_kernel": bench_cpu(kmodel, x1),
        }
        l = lat[f"threads{th}"]
        l["speedup_int8_vs_fp32_eager"] = l["fp32_torchvision_eager"]["median_ms"] / l["int8_kernel"]["median_ms"]
        l["speedup_int8_vs_fp32_folded"] = l["fp32_bn_folded"]["median_ms"] / l["int8_kernel"]["median_ms"]
        print(f"[latency] threads {th}: {l}", flush=True)
    write_json({"experiment": "goal3_full_int8", "tag": "MEASURED", "command": command_line(), "environment": env_info(),
                "checkpoint": args.ckpt, "protocol": __doc__, "quant_engine": engine,
                "calibration_images": f"{args.n_calib} random train_sub images (seed 7)",
                "validation": res["val"], "kernel_agreement": agree, "conformal_100_splits": conf,
                "model_size": sizes, "cpu_latency_batch1": lat, "alpha": ALPHA,
                "activation_qparams": {k: [float(v[0]), int(v[1])] for k, v in sim8.A.items()},
                "runtime_s": time.time() - t0}, f"results/food101c/goal3_int8_{args.ckpt}.json")


if __name__ == "__main__":
    main()
