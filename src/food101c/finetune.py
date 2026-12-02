"""
Goal 2b: full fine-tuning of torchvision ResNet-50 on Food-101 on one 8 GB GPU
(own training loop; only torch / torchvision tooling).

Data path: the official train images are decoded once into 256x256 center
crops (shorter side resized to 256). Augmentation runs on the GPU:
RandomResizedCrop(224, area scale 0.25-1, ratio 3/4-4/3) implemented with
roi_align over the 256 crop, plus horizontal flip. (This sees slightly less of
wide images than cropping from the full JPEG; stated as a protocol detail.)

Recipe: ImageNet weights (V2), SGD Nesterov momentum 0.9, batch 64, label
smoothing 0.1, weight decay 5e-5 on conv/linear weights only, 1 warm-up epoch
then cosine decay, fp16 autocast, channels_last. Trained on train_sub (official
train minus the 7,575-image val split, which stays unseen because it is also
used to tune the conformal methods). Learning rate picked by a short pilot on
val (--pilot); the epoch count is fixed by the compute budget.

Evaluation: val top-1 every epoch; official test top-1 once at the end.

Usage:
  python -m src.food101c.finetune --pilot --lrs 0.01 0.02 0.04 --epochs 2
  python -m src.food101c.finetune --seeds 0 --lr 0.02 --epochs 12
"""

import argparse
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision.ops import roi_align

from . import data
from .common import GpuLock, build_model, command_line, env_info, write_json


def gpu_rrc(x, out=224, scale=(0.25, 1.0), ratio=(3 / 4, 4 / 3), gen=None):
    """Batched RandomResizedCrop + horizontal flip. x: float [B,3,S,S] on GPU."""
    B, _, S, _ = x.shape
    dev = x.device
    area = S * S
    s = torch.empty(B, 10, device=dev).uniform_(scale[0], scale[1], generator=gen) * area
    logr = torch.empty(B, 10, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=gen)
    r = torch.exp(logr)
    w = torch.sqrt(s * r)
    h = torch.sqrt(s / r)
    ok = (w <= S) & (h <= S)
    first = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(B, dtype=torch.long, device=dev))
    w = torch.where(ok.any(1), w.gather(1, first[:, None])[:, 0], torch.full((B,), float(S), device=dev))
    h = torch.where(ok.any(1), h.gather(1, first[:, None])[:, 0], torch.full((B,), float(S), device=dev))
    x0 = torch.rand(B, device=dev, generator=gen) * (S - w)
    y0 = torch.rand(B, device=dev, generator=gen) * (S - h)
    boxes = torch.stack([torch.arange(B, device=dev, dtype=torch.float32), x0, y0, x0 + w, y0 + h], 1)
    crops = roi_align(x, boxes, output_size=(out, out), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(B, device=dev, generator=gen) < 0.5
    crops[flip] = crops[flip].flip(-1)
    return crops


class Prefetcher:
    """Background thread reading shuffled batches from the uint8 memmap."""

    def __init__(self, arr, idx, labels, bs, seed, depth=6):
        self.arr, self.idx, self.labels, self.bs = arr, idx, labels, bs
        self.rng = np.random.default_rng(seed)
        self.depth = depth

    def epoch(self):
        perm = self.rng.permutation(self.idx)
        nb = len(perm) // self.bs
        q = queue.Queue(self.depth)

        def work():
            for b in range(nb):
                ii = np.sort(perm[b * self.bs:(b + 1) * self.bs])
                x = torch.from_numpy(self.arr[ii]).pin_memory()
                y = torch.from_numpy(self.labels[ii])
                q.put((x, y))
            q.put(None)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item
        th.join()

    def __len__(self):
        return len(self.idx) // self.bs


@torch.no_grad()
def evaluate(model, arr, labels, device, bs=250):
    model.eval()
    logits = []
    for i in range(0, arr.shape[0], bs):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(device).float() / 255.0
        x = data.normalize(x).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x).float()
        logits.append(out.cpu())
    logits = torch.cat(logits).numpy()
    return float((logits.argmax(1) == labels).mean()), logits


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def train_sub_indices():
    sp = data.splits()
    val_set = set(sp["val"][0])
    return np.array([i for i, f in enumerate(sp["train_full"][0]) if f not in val_set])


def train(seed, lr, epochs, device, wd=5e-5, bs=64, weights="V2", eval_test=False, tag="", max_steps=None,
          arch="resnet50", clip=None, nesterov=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    arr, labels = data.build_cache("train_full")
    idx = train_sub_indices()
    val_arr, val_y = data.build_cache("val")
    pf = Prefetcher(arr, idx, labels, bs, seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    model = build_model(arch, pretrained=True).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(param_groups(model, wd), lr=lr, momentum=0.9, nesterov=nesterov)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    steps_per_epoch = len(pf)
    total = steps_per_epoch * epochs
    warm = steps_per_epoch

    def lr_at(step):
        if step < warm:
            return lr * (step + 1) / warm
        return 0.5 * lr * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    hist = []
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tl, tn = 0.0, 0
        for x, y in pf.epoch():
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            x = x.to(device, non_blocking=True).float() / 255.0
            x = data.normalize(gpu_rrc(x, gen=gen)).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            tn += len(y)
            step += 1
            if max_steps and step >= max_steps:
                break
        va, _ = evaluate(model, val_arr, val_y, device)
        hist.append({"epoch": ep + 1, "train_loss": tl / tn, "val_top1": va, "elapsed_s": time.time() - t0})
        print(f"[ft{tag}] seed {seed} lr {lr} ep {ep+1}/{epochs} loss {tl/tn:.4f} val {va*100:.2f}% "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        if max_steps and step >= max_steps:
            break
    out = {"arch": arch, "clip": clip, "nesterov": nesterov, "seed": seed, "lr": lr, "epochs": epochs, "wd": wd, "batch": bs, "weights": weights, "history": hist,
           "val_top1": hist[-1]["val_top1"], "train_time_s": time.time() - t0,
           "train_images": int(len(idx))}
    if eval_test:
        te_arr, te_y = data.build_cache("test")
        ta, te_logits = evaluate(model, te_arr, te_y, device)
        out["test_top1"] = ta
        name = ("ftvit" if arch == "vit_b_16" else "ft") + f"_seed{seed}"
        ck = os.path.join(data.cache_dir(), f"{name}.pt")
        torch.save(model.state_dict(), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        np.save(os.path.join(data.cache_dir(), f"{name}_test_logits.npy"), te_logits.astype(np.float32))
        print(f"[ft] seed {seed} TEST top1 {ta*100:.2f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.02, 0.04])
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "vit_b_16"])
    ap.add_argument("--wd", type=float, default=5e-5)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--no-nesterov", action="store_true")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    data.build_cache("train_full")
    with GpuLock():
        if args.pilot:
            runs = [train(100, lr, args.epochs, device, tag="-pilot", max_steps=args.max_steps) for lr in args.lrs]
            best = max(runs, key=lambda r: r["val_top1"])
            write_json({"experiment": "goal2b_finetune_lr_pilot", "tag": "MEASURED", "command": command_line(),
                        "environment": env_info(), "runs": runs, "chosen_lr": best["lr"],
                        "note": "pilot on val only (seed 100); test not touched"},
                       "results/food101c/goal2_finetune_pilot.json")
            return
        for s in args.seeds:
            run = train(s, args.lr, args.epochs, device, wd=args.wd, eval_test=True, max_steps=args.max_steps,
                        arch=args.arch, clip=args.clip, nesterov=not args.no_nesterov)
            sfx = "_vit" if args.arch == "vit_b_16" else ""
            write_json({"experiment": f"goal2b_finetune{sfx}_seed{s}", "tag": "MEASURED", "command": command_line(),
                        "environment": env_info(), "run": run},
                       f"results/food101c/goal2_finetune{sfx}_seed{s}.json")


if __name__ == "__main__":
    main()
