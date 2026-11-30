"""
Goal 2a: tuned linear probe on frozen ImageNet ResNet-50 features (in-house
multinomial logistic regression, full-batch L-BFGS, L2 penalty), the protocol of
Kornblith, Shlens and Le (CVPR 2019), whose tuned-probe Food-101 value is 74.1%.

Choices (backbone weights V1 vs V2, L2 strength) are made on the held-out val
split (75 train images per class). The chosen setting is refit on the full
official train split and evaluated once on the official test split.

Also writes frozen penultimate features to the cache directory (not committed)
for the C-TTA re-measurement script.

Usage: python -m src.food101c.probe
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import data
from .common import GpuLock, command_line, env_info, resnet50, write_json

LAMBDAS = [10.0 ** e for e in np.arange(-6.0, 0.01, 0.5)]


@torch.no_grad()
def extract(files_or_cache, nets, device, bs=200):
    """Penultimate features for each net in `nets` from one decode pass."""
    if isinstance(files_or_cache, np.ndarray):
        arr = files_or_cache
        n = arr.shape[0]
        batches = ((torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])), None) for i in range(0, n, bs))
    else:
        dl = torch.utils.data.DataLoader(data.EvalImages(files_or_cache), batch_size=bs, num_workers=12)
        batches = dl
    feats = {k: [] for k in nets}
    for x, _ in batches:
        x = data.normalize(x.to(device, non_blocking=True).float() / 255.0)
        x = x.to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            for k, net in nets.items():
                feats[k].append(net(x).float().cpu())
    return {k: torch.cat(v).numpy() for k, v in feats.items()}


def lbfgs_logreg(X, y, lam, W0=None, max_iter=500, device="cuda"):
    """min_W,b mean CE(XW + b, y) + lam * ||W||^2 (bias unpenalized)."""
    X = torch.as_tensor(X, device=device)
    y = torch.as_tensor(y, device=device)
    K = int(y.max().item()) + 1
    W = torch.zeros(X.shape[1], K, device=device) if W0 is None else W0[0].clone()
    b = torch.zeros(K, device=device) if W0 is None else W0[1].clone()
    W.requires_grad_(True)
    b.requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-10, line_search_fn="strong_wolfe")
    lossf = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = lossf(X @ W + b, y) + lam * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def acc(X, y, Wb, device="cuda"):
    X = torch.as_tensor(X, device=device)
    pred = (X @ Wb[0] + Wb[1]).argmax(1).cpu().numpy()
    return float((pred == y).mean())


def main():
    device = "cuda"
    t0 = time.time()
    sp = data.splits()
    cdir = data.cache_dir()
    fpath = os.path.join(cdir, "frozen_feats.npz")
    if not os.path.exists(fpath):
        test_arr, test_y = data.build_cache("test")
        with GpuLock():
            nets = {}
            for wname in ["V1", "V2"]:
                net = resnet50(wname, num_classes=None)
                net.fc = nn.Identity()
                nets[wname] = net.eval().to(device).to(memory_format=torch.channels_last)
            ftr = extract(sp["train_full"][0], nets, device)
            fte = extract(test_arr, nets, device)
        np.savez(fpath, trV1=ftr["V1"], trV2=ftr["V2"], teV1=fte["V1"], teV2=fte["V2"],
                 ytr=sp["train_full"][1], yte=test_y)
    z = np.load(fpath)
    ytr_full, yte = z["ytr"], z["yte"]
    # recover the val mask inside train_full ordering
    tr_files = sp["train_full"][0]
    val_set = set(sp["val"][0])
    is_val = np.array([f in val_set for f in tr_files])

    sweep = {}
    best = None
    with GpuLock():
        for wname in ["V1", "V2"]:
            X = z[f"tr{wname}"]
            Xtr, ytr = X[~is_val], ytr_full[~is_val]
            Xva, yva = X[is_val], ytr_full[is_val]
            Wb = None
            for lam in sorted(LAMBDAS, reverse=True):
                Wb = lbfgs_logreg(Xtr, ytr, lam, W0=Wb)
                a = acc(Xva, yva, Wb)
                sweep[f"{wname}_lam{lam:.1e}"] = {"weights": wname, "lambda": lam, "val_top1": a}
                print(f"[probe] {wname} lam={lam:.1e} val top1 {a*100:.2f}%", flush=True)
                if best is None or a > best[2]:
                    best = (wname, lam, a)
        wname, lam, va = best
        Wb = lbfgs_logreg(z[f"tr{wname}"], ytr_full, lam)
        test_top1 = acc(z[f"te{wname}"], yte, Wb)
        Wsave = os.path.join(cdir, "probe_best.pt")
        torch.save({"W": Wb[0].cpu(), "b": Wb[1].cpu(), "weights": wname, "lambda": lam}, Wsave)
    print(f"[probe] chosen {wname} lam={lam:.1e} (val {va*100:.2f}%) -> TEST top1 {test_top1*100:.2f}%", flush=True)
    write_json({
        "experiment": "goal2a_tuned_linear_probe",
        "tag": "MEASURED",
        "command": command_line(),
        "environment": env_info(),
        "protocol": "Frozen torchvision ResNet-50 penultimate features (resize 256, center crop 224, no augmentation). "
                    "In-house multinomial logistic regression, full-batch L-BFGS (strong Wolfe), objective mean CE + "
                    "lambda*||W||^2. Weights {V1, V2} and lambda grid chosen on held-out val (75 img/class of official "
                    "train); refit on full official train; official test evaluated once. Convex and deterministic, so "
                    "a single seed is reported (seed-independent up to floating point).",
        "lambda_grid": LAMBDAS,
        "val_sweep": sweep,
        "chosen": {"weights": wname, "lambda": lam, "val_top1": va},
        "test_top1": test_top1,
        "reference": {"Kornblith2019_tuned_probe_R50": 0.741, "CLIP_table10_R50_probe": 0.713,
                      "prior_repo_head": 0.7132},
        "runtime_s": time.time() - t0,
    }, "results/food101c/goal2_probe.json")


if __name__ == "__main__":
    main()
