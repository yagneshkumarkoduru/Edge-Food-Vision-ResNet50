"""
Food-101-C generation and source-model logits.

For a checkpoint, computes logits on
  * test split: clean + 15 test corruptions x 5 severities (25,250 images each)
  * val split : clean + 4 validation corruptions x 5 severities (7,575 each)
Corruptions are generated on the GPU on the fly from the cached 224 px uint8
images with per-image seeds (src/food101c/corruptions.py), so the benchmark is
reproducible from the official archive and the base seed alone.

Logits are stored as float16 .npy in the cache directory (not committed). Per
condition top-1 accuracy goes to a committed JSON (Food-101-C accuracy table).

Usage: python -m src.food101c.make_logits --ckpt ft_seed0 [--splits test val]
"""

import argparse
import os
import time

import numpy as np
import torch

from . import data
from .common import GpuLock, command_line, env_info, resnet50, write_json
from .corruptions import TEST_CORRUPTIONS, VAL_CORRUPTIONS, corrupt

BASE_SEED = 0


def load_model(ckpt, device):
    m = resnet50(None)
    m.load_state_dict(torch.load(os.path.join(data.cache_dir(), ckpt + ".pt"), map_location="cpu"))
    return m.eval().to(device).to(memory_format=torch.channels_last)


@torch.no_grad()
def logits_for(model, arr, name, sev, device, bs=250):
    out = np.empty((arr.shape[0], 101), dtype=np.float16)
    for i in range(0, arr.shape[0], bs):
        x = torch.from_numpy(np.ascontiguousarray(arr[i:i + bs])).to(device).float() / 255.0
        if sev > 0:
            x = corrupt(x, name, sev, range(i, i + x.shape[0]), BASE_SEED)
        x = data.normalize(x).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            out[i:i + x.shape[0]] = model(x).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    odir = os.path.join(data.cache_dir(), f"logits_{args.ckpt}")
    os.makedirs(odir, exist_ok=True)
    table = {}
    t0 = time.time()
    with GpuLock():
        model = load_model(args.ckpt, device)
        for split in args.splits:
            arr, y = data.build_cache(split)
            conds = [("clean", 0)] + [(c, s) for c in (TEST_CORRUPTIONS if split == "test" else VAL_CORRUPTIONS)
                                      for s in range(1, 6)]
            for name, sev in conds:
                fn = os.path.join(odir, f"{split}_{name}_s{sev}.npy")
                if os.path.exists(fn):
                    lg = np.load(fn)
                else:
                    t1 = time.time()
                    lg = logits_for(model, arr, name, sev, device)
                    np.save(fn, lg)
                    print(f"[logits] {split} {name} s{sev}: {time.time()-t1:.0f}s", flush=True)
                acc = float((lg.astype(np.float32).argmax(1) == y).mean())
                table[f"{split}/{name}/s{sev}"] = acc
                print(f"[acc] {split} {name} s{sev}: {acc*100:.2f}%", flush=True)
    summ = {}
    for split in args.splits:
        cs = TEST_CORRUPTIONS if split == "test" else VAL_CORRUPTIONS
        summ[split] = {
            "clean_top1": table[f"{split}/clean/s0"],
            "mean_corrupted_top1": float(np.mean([table[f"{split}/{c}/s{s}"] for c in cs for s in range(1, 6)])),
            "per_severity_top1": {s: float(np.mean([table[f"{split}/{c}/s{s}"] for c in cs])) for s in range(1, 6)},
        }
    write_json({"experiment": f"food101c_accuracy_{args.ckpt}", "tag": "MEASURED", "command": command_line(),
                "environment": env_info(), "base_seed": BASE_SEED, "checkpoint": args.ckpt,
                "top1": table, "summary": summ, "runtime_s": time.time() - t0},
               f"results/food101c/food101c_accuracy_{args.ckpt}.json")


if __name__ == "__main__":
    main()
