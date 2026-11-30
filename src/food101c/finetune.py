"""
Goal 2b: full fine-tuning of torchvision ResNet-50 on Food-101 on one 8 GB GPU
(own training loop; only torch / torchvision tooling).

Recipe: ImageNet weights, SGD (Nesterov, momentum 0.9), batch 64, label smoothing
0.1, weight decay on conv/linear weights only, 1 warm-up epoch then cosine decay,
RandomResizedCrop(224, scale 0.25-1) + horizontal flip, fp16 autocast,
channels_last. Trained on train_sub (official train minus the 7,575-image val
split, which stays unseen for the conformal-method tuning). Learning rate is
picked by a short pilot on val (--pilot); epochs fixed by the budget.

Evaluation: val top-1 every epoch; official test top-1 once at the end.

Usage:
  python -m src.food101c.finetune --pilot --lrs 0.005 0.01 0.02 --epochs 2
  python -m src.food101c.finetune --seed 0 --lr 0.01 --epochs 12
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from . import data
from .common import GpuLock, command_line, env_info, resnet50, write_json


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, files, labels, size=224):
        self.files, self.labels = files, labels
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.25, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert("RGB")
        return self.tf(im), int(self.labels[i])


@torch.no_grad()
def evaluate(model, arr, labels, device, bs=250):
    model.eval()
    correct = 0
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


def train(seed, lr, epochs, device, wd=5e-5, bs=64, weights="V2", eval_test=False, tag="", max_steps=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    sp = data.splits()
    files, labels = sp["train_sub"]
    val_arr, val_y = data.build_cache("val")
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(TrainSet(files, labels), batch_size=bs, shuffle=True, num_workers=12,
                                     drop_last=True, persistent_workers=True, pin_memory=True, generator=g,
                                     prefetch_factor=4)
    model = resnet50(weights).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(param_groups(model, wd), lr=lr, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    steps_per_epoch = len(dl)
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
        for x, y in dl:
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            x = data.normalize(x.to(device, non_blocking=True).float() / 255.0).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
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
              f"({(time.time()-t0)/60:.1f} min, {tn/(time.time()-t0):.0f} img/s cumulative)", flush=True)
        if max_steps and step >= max_steps:
            break
    out = {"seed": seed, "lr": lr, "epochs": epochs, "wd": wd, "batch": bs, "weights": weights, "history": hist,
           "val_top1": hist[-1]["val_top1"], "train_time_s": time.time() - t0}
    if eval_test:
        te_arr, te_y = data.build_cache("test")
        ta, te_logits = evaluate(model, te_arr, te_y, device)
        out["test_top1"] = ta
        ck = os.path.join(data.cache_dir(), f"ft_seed{seed}.pt")
        torch.save(model.state_dict(), ck)
        np.save(os.path.join(data.cache_dir(), f"ft_seed{seed}_test_logits.npy"), te_logits.astype(np.float32))
        print(f"[ft] seed {seed} TEST top1 {ta*100:.2f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    with GpuLock():
        if args.pilot:
            runs = [train(100, lr, args.epochs, device, tag="-pilot", max_steps=args.max_steps) for lr in args.lrs]
            best = max(runs, key=lambda r: r["val_top1"])
            write_json({"experiment": "goal2b_finetune_lr_pilot", "tag": "MEASURED", "command": command_line(),
                        "environment": env_info(), "runs": runs, "chosen_lr": best["lr"],
                        "note": "pilot on val only (seed 100); test not touched"},
                       "results/food101c/goal2_finetune_pilot.json")
            return
        runs = []
        for s in args.seeds:
            runs.append(train(s, args.lr, args.epochs, device, eval_test=True))
            write_json({"experiment": f"goal2b_finetune_seed{s}", "tag": "MEASURED", "command": command_line(),
                        "environment": env_info(), "run": runs[-1]},
                       f"results/food101c/goal2_finetune_seed{s}.json")


if __name__ == "__main__":
    main()
