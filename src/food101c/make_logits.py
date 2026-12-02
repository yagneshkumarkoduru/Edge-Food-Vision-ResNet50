"""
Food-101-C generation and source-model (no adaptation) logits.

For a checkpoint and a list of stream seeds, computes logits on
  * test split: clean (all 25,250 images) + 15 test corruptions x 5 severities
    (on the union of the stream images of the given seeds)
  * val split : clean (all 7,575) + the training-only shift families x 5 severities
    (on the union of the val stream images of the given seeds)
Corruptions are generated on the GPU on the fly from the cached 224 px uint8
images with per-image seeds (src/food101c/corruptions.py), so the benchmark is
reproducible from the official archive and the base seed alone.

Logits are stored as float16 [n, 101] .npy in the cache directory (rows that
were not needed are NaN). Per-condition top-1 goes to a committed JSON.

Usage: python -m src.food101c.make_logits --ckpt ft_seed0 --seeds 0 [--splits test val]
"""

import argparse
import os
import time

import numpy as np
import torch

from . import data
from .common import arch_of, build_model, command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS, TRAIN_SHIFTS, corrupt
from .streams import base_split, stream_indices

BASE_SEED = 0


def load_model(ckpt, device):
    m = build_model(arch_of(ckpt), pretrained=False)
    m.load_state_dict(torch.load(os.path.join(data.cache_dir(), ckpt + ".pt"), map_location="cpu"))
    return m.eval().to(device).to(memory_format=torch.channels_last)


def conditions(split):
    cs = TEST_CORRUPTIONS if split == "test" else TRAIN_SHIFTS
    return [("clean", 0)] + [(c, s) for c in cs for s in range(1, 6)]


def needed_indices(split, seeds):
    idx = [np.concatenate(stream_indices(split, s)) for s in seeds]
    return np.unique(np.concatenate(idx))


def load_batch(arr, ii, device):
    """uint8 rows ii (any order) -> float [B,3,224,224] in [0,1] on device."""
    order = np.argsort(ii)
    x = np.empty((len(ii), 3, 224, 224), dtype=np.uint8)
    x[order] = arr[ii[order]]
    return torch.from_numpy(x).to(device).float() / 255.0


@torch.no_grad()
def logits_for(model, arr, name, sev, idx, device, bs=200):
    out = np.full((arr.shape[0], 101), np.nan, dtype=np.float16)
    for i in range(0, len(idx), bs):
        ii = idx[i:i + bs]
        x = load_batch(arr, ii, device)
        if sev > 0:
            x = corrupt(x, name, sev, ii, BASE_SEED)
        x = data.normalize(x).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            out[ii] = model(x).float().cpu().numpy()
    return out


def logits_path(ckpt, split, name, sev):
    return os.path.join(data.cache_dir(), f"logits_{ckpt}", f"{split}_{name}_s{sev}.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    os.makedirs(os.path.join(data.cache_dir(), f"logits_{args.ckpt}"), exist_ok=True)
    table, timing = {}, {}
    t0 = time.time()
    model = load_model(args.ckpt, device)
    for split in args.splits:
        arr, y = data.build_cache(base_split(split))
        need = needed_indices(split, args.seeds)
        for name, sev in conditions(split):
            if split == "testcal" and sev == 0:
                continue                       # clean pool logits are rows of the test clean logits
            fn = logits_path(args.ckpt, split, name, sev)
            idx = np.arange(arr.shape[0]) if sev == 0 else need
            if os.path.exists(fn):
                lg = np.load(fn)
            else:
                t1 = time.time()
                lg = logits_for(model, arr, name, sev, idx, device)
                np.save(fn + ".tmp.npy", lg)
                os.replace(fn + ".tmp.npy", fn)
                timing[f"{split}/{name}/s{sev}"] = {"secs": time.time() - t1, "images": int(len(idx))}
                print(f"[logits] {split} {name} s{sev}: {len(idx)} imgs {time.time()-t1:.0f}s", flush=True)
            acc = float((lg[idx].astype(np.float32).argmax(1) == y[idx]).mean())
            table[f"{split}/{name}/s{sev}"] = acc
            print(f"[acc] {split} {name} s{sev}: {acc*100:.2f}%", flush=True)
    summ = {}
    for split in [s for s in args.splits if f"{s}/clean/s0" in table]:
        cs = TEST_CORRUPTIONS if split == "test" else TRAIN_SHIFTS
        summ[split] = {
            "clean_top1": table[f"{split}/clean/s0"],
            "mean_corrupted_top1": float(np.mean([table[f"{split}/{c}/s{s}"] for c in cs for s in range(1, 6)])),
            "per_severity_top1": {s: float(np.mean([table[f"{split}/{c}/s{s}"] for c in cs])) for s in range(1, 6)},
        }
    write_json({"experiment": f"food101c_accuracy_{args.ckpt}", "tag": "MEASURED", "command": command_line(),
                "environment": env_info(), "base_seed": BASE_SEED, "checkpoint": args.ckpt, "stream_seeds": args.seeds,
                "note": "clean rows: whole split; corrupted rows: union of the stream images of the given seeds",
                "top1": table, "summary": summ, "timing": timing, "runtime_s": time.time() - t0},
               f"results/food101c/food101c_accuracy_{args.ckpt}_{'-'.join(args.splits)}.json")


if __name__ == "__main__":
    main()
