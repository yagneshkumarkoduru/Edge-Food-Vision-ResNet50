"""
Second dataset for the label-free conformal study: CIFAR-100 / CIFAR-100-C (GPU stage).

Per seed this script
  1. trains an in-house CIFAR ResNet-18 (torchvision resnet18 with a 3x3 stem and no max-pool)
     on the 50,000 CIFAR-100 training images with a fixed recipe (no tuning on test);
  2. writes source-model logits for
       test    : clean + the 15 official CIFAR-100-C test corruptions x 5 severities
                 (Hendrycks and Dietterich 2019, zenodo record 3555552),
       testcal : clean + 12 training-only shift families on the calibration pool:
                 the 4 official CIFAR-100-C extra corruptions (speckle noise, Gaussian blur,
                 spatter, saturate) and the 8 in-house families of src/food101c/corruptions.py,
                 generated at 224 px on bilinearly upsampled images and area-downsampled to 32 px
                 (their geometry is defined for 224 px images);
  3. runs ETA (src/food101c/eta_streams.run_stream, official settings, K = 100) on every stream;
  4. quantizes the model to INT8 (FX static PTQ, x86, per-channel weights, 1,024 clean training
     images for calibration) and writes INT8 logits for the same rows (CPU);
  5. measures cost: model size, CPU latency FP32 vs INT8, and the per-batch time and peak GPU
     memory of a forward pass versus an ETA step (forward, backward, forward) for this model and
     for a ResNet-50 at 224 px.
The calibration pool and the evaluation set are fixed disjoint subsets of the 10,000 test images
(src/food101c/streams.py, CP_DATASET=cifar100). Output layout matches the Food-101-C caches, so
src/food101c/bench.py, meta_margin.py and curves_cpu.py run unchanged on it.

Usage (on the instance): CP_DATASET=cifar100 python -m src.cifar100c.run --seed 0 --data DIR
"""

import argparse
import copy
import json
import os
import pickle
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.food101c.corruptions import TEST_CORRUPTIONS, TRAIN_SHIFTS, VAL_CORRUPTIONS, corrupt
from src.food101c.eta_streams import run_stream
from src.food101c.streams import BATCH, PILOT, C100_POOL, stream_indices

MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)
K = 100
EXTRA = [s for s in TRAIN_SHIFTS if s not in VAL_CORRUPTIONS]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_cifar(d):
    with open(os.path.join(d, "cifar-100-python", "train"), "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(os.path.join(d, "cifar-100-python", "test"), "rb") as f:
        te = pickle.load(f, encoding="bytes")
    Xtr = tr[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    Xte = te[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    return Xtr, np.array(tr[b"fine_labels"]), Xte, np.array(te[b"fine_labels"])


def c_images(d, name, sev, idx):
    """Official CIFAR-100-C images (uint8 NCHW) for severity sev and test indices idx."""
    arr = np.load(os.path.join(d, "CIFAR-100-C", name + ".npy"), mmap_mode="r")
    return np.ascontiguousarray(arr[(sev - 1) * 10000 + np.asarray(idx)].transpose(0, 3, 1, 2))


def resnet18_cifar():
    m = torchvision.models.resnet18(num_classes=K)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def norm(x_u8, dev):
    x = torch.as_tensor(x_u8, device=dev).float() / 255.0
    return (x - MEAN.to(dev)) / STD.to(dev)


def train(Xtr, ytr, seed, dev, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = resnet18_cifar().to(dev).to(memory_format=torch.channels_last)
    X = torch.as_tensor(Xtr, device=dev)
    Y = torch.as_tensor(ytr, device=dev)
    bs, n = 128, len(Xtr)
    steps = epochs * (n // bs)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    warm = n // bs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        tot = 0.0
        for i in range(n // bs):
            idx = perm[i * bs:(i + 1) * bs]
            x = X[idx].float() / 255.0
            # random crop with 4-pixel reflect padding and horizontal flip, on the GPU
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            ox, oy = torch.randint(0, 9, (2,), generator=g, device=dev).tolist()
            x = x[:, :, oy:oy + 32, ox:ox + 32]
            flip = torch.rand(bs, device=dev, generator=g) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            x = ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), Y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        hist.append({"epoch": ep + 1, "train_loss": tot / (n // bs), "elapsed_s": time.time() - t0})
        log(f"epoch {ep + 1}/{epochs} loss {tot / (n // bs):.3f}")
    return model.eval(), hist


@torch.no_grad()
def logits_of(model, X_u8, dev, bs=500):
    out = []
    for i in range(0, len(X_u8), bs):
        x = norm(X_u8[i:i + bs], dev)
        if dev == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(model(x).float().cpu().numpy())
        else:
            out.append(model(x).numpy())
    return np.concatenate(out)


@torch.no_grad()
def inhouse(Xte, name, sev, idx, dev):
    """In-house training family at 224 px on upsampled images, area-downsampled to 32 px, 8-bit."""
    out = []
    for i in range(0, len(idx), 100):
        ii = np.asarray(idx[i:i + 100])
        x = torch.as_tensor(Xte[ii], device=dev).float() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = corrupt(x, name, sev, ii, base_seed=0)
        x = F.interpolate(x, size=(32, 32), mode="area")
        out.append(torch.round(x.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def condition_images(d, Xte, split, name, sev, idx, dev):
    if sev == 0:
        return Xte[idx]
    if split == "test" or name in VAL_CORRUPTIONS:
        return c_images(d, name, sev, idx)
    return inhouse(Xte, name, sev, idx, dev)


def conditions(split):
    cs = TEST_CORRUPTIONS if split == "test" else TRAIN_SHIFTS
    return [("clean", 0)] + [(c, s) for c in cs for s in range(1, 6)]


def quantize(model_cpu, calib_u8):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    ex = norm(calib_u8[:8], "cpu")
    prep = prepare_fx(copy.deepcopy(model_cpu).eval(), get_default_qconfig_mapping("x86"), (ex,))
    with torch.no_grad():
        for i in range(0, len(calib_u8), 128):
            prep(norm(calib_u8[i:i + 128], "cpu"))
    return convert_fx(prep)


def state_mb(m):
    import io
    b = io.BytesIO()
    torch.save(m.state_dict(), b)
    return b.getbuffer().nbytes / 1e6


@torch.no_grad()
def cpu_latency(m, x, threads, runs=200):
    torch.set_num_threads(threads)
    for _ in range(20):
        m(x)
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        m(x)
        ts.append((time.perf_counter() - t) * 1e3)
    return {"threads": threads, "batch": int(x.shape[0]), "p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def eta_cost(model, x, dev, reps=20):
    try:
        return _eta_cost(model, x, dev, reps)
    except Exception as e:          # a cost probe must never fail the run
        return {"error": repr(e)}


def _ac(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev == "cuda" else torch.autocast("cpu", enabled=False)


def _eta_cost(model, x, dev, reps=20):
    """Per-batch time and peak memory: inference forward vs one ETA step (forward, backward, forward),
    fp16 autocast on the GPU as in run_stream."""
    res = {}
    m = copy.deepcopy(model).to(dev)
    m.eval()
    torch.cuda.synchronize() if dev == "cuda" else None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    with torch.no_grad(), _ac(dev):
        for _ in range(3):
            m(x)
        t = time.perf_counter()
        for _ in range(reps):
            m(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        res["forward_ms"] = (time.perf_counter() - t) * 1e3 / reps
    if dev == "cuda":
        res["forward_peak_MB"] = (torch.cuda.max_memory_allocated() - base) / 1e6
        torch.cuda.reset_peak_memory_stats()
    from src.food101c.eta_streams import configure_eta, softmax_entropy
    params = configure_eta(m)
    opt = torch.optim.SGD(params, lr=0.00025, momentum=0.9)

    def step():
        with _ac(dev):
            out = m(x).float()
        loss = softmax_entropy(out).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), _ac(dev):
            m(x)
    for _ in range(3):
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    for _ in range(reps):
        step()
    if dev == "cuda":
        torch.cuda.synchronize()
        res["eta_peak_MB"] = (torch.cuda.max_memory_allocated() - base) / 1e6
    res["eta_step_ms"] = (time.perf_counter() - t) * 1e3 / reps
    res["eta_over_forward_time"] = res["eta_step_ms"] / res["forward_ms"]
    if dev == "cuda":
        res["eta_over_forward_memory"] = res["eta_peak_MB"] / max(res["forward_peak_MB"], 1e-9)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=2 if PILOT else 30)
    args = ap.parse_args()
    dev = "cuda"
    cache = os.environ["FOOD101_CACHE"]
    out = os.environ["RUN_OUT"]
    os.makedirs(cache, exist_ok=True)
    os.makedirs(os.path.join(out, "results", "cifar100c"), exist_ok=True)
    Xtr, ytr, Xte, yte = load_cifar(args.data)
    np.save(os.path.join(cache, "test_labels.npy"), yte)
    np.save(os.path.join(cache, "val_labels.npy"), yte[:0])
    s = args.seed
    rec = {"experiment": f"cifar100c_seed{s}", "tag": "MEASURED", "seed": s, "pilot": PILOT,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    t0 = time.time()
    model, hist = train(Xtr, ytr, s, dev, args.epochs)
    rec["train"] = {"recipe": "ResNet-18 (3x3 stem, no max-pool), SGD nesterov lr 0.1 wd 5e-4 batch 128, 1 warm-up "
                    "epoch then cosine, random crop (reflect pad 4, one offset per batch) + per-image flip, AMP fp16, all 50,000 training images",
                    "epochs": args.epochs, "history": hist, "train_s": time.time() - t0}
    torch.save(model.state_dict(), os.path.join(cache, f"c100_seed{s}.pt"))
    clean = logits_of(model, Xte, dev)
    rec["clean_test_top1"] = float((clean.argmax(1) == yte).mean())
    log("clean top-1", rec["clean_test_top1"])
    model_cpu = copy.deepcopy(model).float().cpu().eval()
    qmodel = quantize(model_cpu, Xtr[np.random.default_rng(s).choice(len(Xtr), 1024, replace=False)])
    torch.set_num_threads(os.cpu_count())
    qclean = logits_of(qmodel, Xte, "cpu")
    rec["int8"] = {"quantization": "FX static PTQ, x86 backend, default qconfig (per-channel int8 weights, 8-bit "
                   "activations), 1,024 clean training images for calibration",
                   "clean_test_top1_int8": float((qclean.argmax(1) == yte).mean()),
                   "top1_agreement": float((qclean.argmax(1) == clean.argmax(1)).mean()),
                   "size_MB": {"fp32": state_mb(model_cpu), "int8": state_mb(qmodel)},
                   "latency_cpu": {"fp32": [cpu_latency(model_cpu, norm(Xte[:1], "cpu"), 1), cpu_latency(model_cpu, norm(Xte[:64], "cpu"), os.cpu_count(), 30)],
                                   "int8": [cpu_latency(qmodel, norm(Xte[:1], "cpu"), 1), cpu_latency(qmodel, norm(Xte[:64], "cpu"), os.cpu_count(), 30)]}}
    torch.set_num_threads(os.cpu_count())
    log("int8", rec["int8"]["clean_test_top1_int8"], rec["int8"]["size_MB"])
    model_gpu = model.to(dev)
    per_cond = {}
    for split in ("test", "testcal"):
        cl, sh = stream_indices(split, s)
        need = np.unique(np.concatenate([cl, sh])) if split == "test" else C100_POOL
        for name, sev in conditions(split):
            tc = time.time()
            imgs = condition_images(args.data, Xte, split, name, sev, need, dev)
            z = np.full((10000, K), np.nan, dtype=np.float16)
            zq = np.full((10000, K), np.nan, dtype=np.float16)
            z[need] = logits_of(model_gpu, imgs, dev)
            zq[need] = logits_of(qmodel, imgs, "cpu")
            if sev == 0:
                z, zq = clean.astype(np.float16), qclean.astype(np.float16)
            for ck, arr in (("c100", z), ("c100q", zq)):
                dd = os.path.join(cache, f"logits_{ck}_seed{s}")
                os.makedirs(dd, exist_ok=True)
                np.save(os.path.join(dd, f"{split}_{name}_s{sev}.npy"), arr)
            # ETA stream: clean prefix (clean images) then the condition (paired images)
            pos = {int(v): j for j, v in enumerate(need)}
            sx = np.concatenate([Xte[cl], imgs[[pos[int(v)] for v in sh]]])
            sy = np.concatenate([yte[cl], yte[sh]])
            nb = (len(sx) + BATCH - 1) // BATCH
            ze, nsel = run_stream(model_gpu, lambda b: norm(sx[b * BATCH:(b + 1) * BATCH], dev).contiguous(
                memory_format=torch.channels_last), nb, K=K)
            de = os.path.join(cache, f"eta_c100_seed{s}")
            os.makedirs(de, exist_ok=True)
            np.save(os.path.join(de, f"{split}_seed{s}_{name}_s{sev}.npy"), ze)
            zz = z[sh].astype(np.float32)
            per_cond[f"{split}/{name}/s{sev}"] = {
                "top1_src": float((zz.argmax(1) == yte[sh]).mean()),
                "top1_int8": float((zq[sh].astype(np.float32).argmax(1) == yte[sh]).mean()),
                "top1_eta_shift": float((ze[len(cl):].astype(np.float32).argmax(1) == sy[len(cl):]).mean()),
                "eta_selected": int(nsel), "secs": time.time() - tc}
            log(split, name, sev, {k: round(v, 3) if isinstance(v, float) else v for k, v in per_cond[f'{split}/{name}/s{sev}'].items()})
    rec["per_condition"] = per_cond
    tests = [v for k, v in per_cond.items() if k.startswith("test/") and not k.endswith("/s0")]
    rec["summary"] = {k: float(np.mean([v[k] for v in tests])) for k in ("top1_src", "top1_int8", "top1_eta_shift")}
    xb = norm(Xte[:64], dev).contiguous(memory_format=torch.channels_last)
    rec["cost_gpu"] = {"resnet18_cifar_b64": eta_cost(model_gpu.float(), xb, dev)}
    r50 = torchvision.models.resnet50(num_classes=101).to(dev)
    rec["cost_gpu"]["resnet50_224_b64"] = eta_cost(r50, torch.randn(64, 3, 224, 224, device=dev), dev, reps=10)
    torch.set_num_threads(os.cpu_count())
    rec["cost_cpu"] = {"resnet18_cifar_b64": eta_cost(model_cpu, norm(Xte[:64], "cpu"), "cpu", reps=5)}
    rec["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "results", "cifar100c", f"run_c100_seed{s}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    log("done", rec["summary"], rec["cost_gpu"])


if __name__ == "__main__":
    main()
