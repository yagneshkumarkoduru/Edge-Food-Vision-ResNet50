"""
Proxy-feedback conformal (PFC): the self-supervised rotation proxy.

1. A rotation head (linear, 4-way) is trained on the frozen penultimate features
   of the fine-tuned classifier, using rotated train_sub images (0/90/180/270
   degrees). The backbone is not changed, so the main-task logits are identical
   to the other methods'.
2. Proxy streams: every stream image (after its corruption) is rotated by a
   deterministic pseudo-random r in {0, 1, 2, 3} (a function of the image index,
   condition and severity, never of the label) and passed once more through the
   backbone; the rotation head's 4-way probabilities are stored. At test time the
   proxy label r is known exactly, at the cost of one extra forward pass per image.
   For the ETA streams the proxy pass runs inside eta_streams (--proxy) with the
   adapted model.

Usage:
  python -m src.food101c.proxy train --ckpt ft_seed0
  python -m src.food101c.proxy streams --ckpt ft_seed0 --seeds 0 --splits testcal test
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import data
from .common import command_line, env_info, write_json
from .corruptions import corrupt, image_seed
from .make_logits import BASE_SEED, conditions, load_batch, load_model, needed_indices
from .streams import base_split

ROTS = 4


def rotation_labels(name, sev, idx):
    """Deterministic proxy rotation per (condition, severity, image index); label-independent."""
    nm = "gaussian_noise" if name == "clean" else name
    return np.array([image_seed(7, nm, sev, int(i)) % ROTS for i in idx], dtype=np.int64)


def rotate(x, r):
    """x [B,3,H,W] square; r [B] in {0..3}: rotate each image by r*90 degrees."""
    out = x.clone()
    for k in range(1, ROTS):
        m = torch.as_tensor(r == k, device=x.device)
        if m.any():
            out[m] = torch.rot90(x[m], k, dims=(2, 3))
    return out


class FeatureTap:
    """Captures the input of the final classifier module (penultimate features)."""

    def __init__(self, model):
        mod = model.fc if hasattr(model, "fc") else model.heads
        self.feat = None
        self.h = mod.register_forward_pre_hook(self._hook)

    def _hook(self, module, inp):
        self.feat = inp[0]

    def remove(self):
        self.h.remove()


def rot_head_path(ckpt):
    return os.path.join(data.cache_dir(), f"rothead_{ckpt}.pt")


def proxy_path(ckpt, split, name, sev):
    return os.path.join(data.cache_dir(), f"proxy_{ckpt}", f"{split}_{name}_s{sev}.npy")


def load_rot_head(ckpt, device):
    sd = torch.load(rot_head_path(ckpt), map_location="cpu")
    head = nn.Linear(sd["weight"].shape[1], ROTS)
    head.load_state_dict(sd)
    return head.to(device).eval()


@torch.no_grad()
def collect_rot_features(model, tap, arr, idx, device, bs=128, max_imgs=None):
    off = (arr.shape[-1] - 224) // 2
    feats, labels = [], []
    idx = idx if max_imgs is None else idx[:max_imgs]
    for i in range(0, len(idx), bs):
        ii = np.sort(idx[i:i + bs])
        x = torch.from_numpy(np.ascontiguousarray(arr[ii, :, off:off + 224, off:off + 224])).to(device).float() / 255.0
        x = data.normalize(x)
        for k in range(ROTS):
            xr = torch.rot90(x, k, dims=(2, 3)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                model(xr)
            feats.append(tap.feat.float().half().cpu())
            labels.append(torch.full((len(ii),), k, dtype=torch.long))
    return torch.cat(feats), torch.cat(labels)


def train_head(args):
    device = "cuda"
    t0 = time.time()
    model = load_model(args.ckpt, device)
    tap = FeatureTap(model)
    arr, _ = data.build_cache("train_full")
    sp = data.splits()
    val_set = set(sp["val"][0])
    tr_idx = np.array([i for i, f in enumerate(sp["train_full"][0]) if f not in val_set])
    rng = np.random.default_rng(0)
    tr_idx = rng.permutation(tr_idx)
    n_tr = 4000 if os.environ.get("FOOD_PILOT", "0") == "1" else None
    Xtr, ytr = collect_rot_features(model, tap, arr, tr_idx, device, max_imgs=n_tr)
    varr, _ = data.build_cache("val")
    Xva, yva = collect_rot_features(model, tap, varr, np.arange(varr.shape[0]), device)
    tap.remove()
    torch.manual_seed(0)
    head = nn.Linear(Xtr.shape[1], ROTS).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    n = len(ytr)
    for ep in range(3):
        perm = torch.randperm(n)
        for b in range(0, n, 1024):
            j = perm[b:b + 1024]
            loss = lossf(head(Xtr[j].to(device).float()), ytr[j].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((head(Xva.to(device).float()).argmax(1).cpu() == yva).float().mean())
    torch.save(head.state_dict(), rot_head_path(args.ckpt))
    print(f"[proxy] rotation head val accuracy {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    write_json({"experiment": f"proxy_rotation_head_{args.ckpt}", "tag": "MEASURED", "command": command_line(),
                "environment": env_info(), "train_images": int(n // ROTS), "val_rotation_accuracy": acc,
                "head": "linear 4-way on frozen penultimate features, Adam lr 1e-3, 3 epochs",
                "runtime_s": time.time() - t0}, f"results/food101c/proxy_rothead_{args.ckpt}.json")


@torch.no_grad()
def proxy_streams(args):
    device = "cuda"
    t0 = time.time()
    model = load_model(args.ckpt, device)
    tap = FeatureTap(model)
    head = load_rot_head(args.ckpt, device)
    os.makedirs(os.path.join(data.cache_dir(), f"proxy_{args.ckpt}"), exist_ok=True)
    log = {}
    for split in args.splits:
        arr, _ = data.build_cache(base_split(split))
        need = needed_indices(split, args.seeds)
        for name, sev in conditions(split):
            fn = proxy_path(args.ckpt, split, name, sev)
            if os.path.exists(fn):
                continue
            out = np.full((arr.shape[0], ROTS), np.nan, dtype=np.float16)
            for i in range(0, len(need), 200):
                ii = need[i:i + 200]
                x = load_batch(arr, ii, device)
                if sev > 0:
                    x = corrupt(x, name, sev, ii, BASE_SEED)
                x = rotate(data.normalize(x), rotation_labels(name, sev, ii)).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.float16):
                    model(x)
                out[ii] = torch.softmax(head(tap.feat.float()), 1).cpu().numpy()
            np.save(fn + ".tmp.npy", out)
            os.replace(fn + ".tmp.npy", fn)
            r = rotation_labels(name, sev, need)
            acc = float((out[need].astype(np.float32).argmax(1) == r).mean())
            log[f"{split}/{name}/s{sev}"] = acc
            print(f"[proxy] {split} {name} s{sev}: rotation acc {acc:.4f}", flush=True)
    tap.remove()
    write_json({"experiment": f"proxy_streams_{args.ckpt}", "tag": "MEASURED", "command": command_line(),
                "environment": env_info(), "rotation_accuracy": log, "runtime_s": time.time() - t0},
               f"results/food101c/proxy_streams_{args.ckpt}_{'-'.join(args.splits)}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "streams"])
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--splits", nargs="+", default=["testcal", "test"])
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    (train_head if args.mode == "train" else proxy_streams)(args)


if __name__ == "__main__":
    main()
