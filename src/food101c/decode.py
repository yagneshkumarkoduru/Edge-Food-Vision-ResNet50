"""
Torch-free decoding of Food-101 splits into uint8 caches [N, 3, 224, 224]
(shorter side 256 bilinear-antialiased, center crop 224). Kept free of torch
imports so spawned worker processes stay small on Windows.

Usage: python -m src.food101c.decode val test
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

VAL_PER_CLASS = 75
SPLIT_SEED = 20261201


def food_root():
    root = os.environ.get("FOOD101_ROOT")
    if root:
        return root
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    return os.path.abspath(os.path.join(repo, "..", "..", "data", "food-101", "food-101"))


def cache_dir():
    d = os.environ.get("FOOD101_CACHE") or os.path.join(os.path.dirname(food_root()), "cache")
    os.makedirs(d, exist_ok=True)
    return d


def classes():
    with open(os.path.join(food_root(), "meta", "classes.txt")) as f:
        return [l.strip() for l in f if l.strip()]


def _read_split(name):
    with open(os.path.join(food_root(), "meta", f"{name}.json")) as f:
        d = json.load(f)
    files, labels = [], []
    for ci, c in enumerate(classes()):
        for rel in d[c]:
            files.append(os.path.join(food_root(), "images", rel + ".jpg"))
            labels.append(ci)
    return files, np.array(labels, dtype=np.int64)


def splits():
    """dict name -> (files, labels) for train_sub, val, train_full, test."""
    tr_files, tr_labels = _read_split("train")
    te_files, te_labels = _read_split("test")
    rng = np.random.default_rng(SPLIT_SEED)
    val_mask = np.zeros(len(tr_labels), dtype=bool)
    for c in np.unique(tr_labels):
        idx = np.where(tr_labels == c)[0]
        val_mask[rng.choice(idx, VAL_PER_CLASS, replace=False)] = True
    tr_files = np.array(tr_files)
    return {
        "train_sub": (list(tr_files[~val_mask]), tr_labels[~val_mask]),
        "val": (list(tr_files[val_mask]), tr_labels[val_mask]),
        "train_full": (list(tr_files), tr_labels),
        "test": (te_files, te_labels),
    }


def load_eval_image(path, size=224, resize=256):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = resize / min(w, h)
    nw, nh = max(resize, round(w * s)), max(resize, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR, reducing_gap=None)
    left, top = (nw - size) // 2, (nh - size) // 2
    im = im.crop((left, top, left + size, top + size))
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def _chunk_job(args):
    paths, out_path, start, size = args
    arr = np.load(out_path, mmap_mode="r+")
    for k, p in enumerate(paths):
        arr[start + k] = load_eval_image(p, size=size)
    arr.flush()
    return start


def build_cache(split_name, workers=None, size=None):
    """val/test: 224 eval crops. train_full: 256x256 center crops (training draws
    random-resized crops from these on the GPU; the central 224 equals the eval crop)."""
    if size is None:
        size = 256 if split_name == "train_full" else 224
    workers = workers or os.cpu_count()
    files, labels = splits()[split_name]
    path = os.path.join(cache_dir(), f"{split_name}_{size}_u8.npy")
    lab_path = os.path.join(cache_dir(), f"{split_name}_labels.npy")
    done_flag = path + ".done"
    if os.path.exists(done_flag):
        return np.load(path, mmap_mode="r"), np.load(lab_path)
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(files), 3, size, size))
    del arr
    CH = 500
    jobs = [(files[i:i + CH], path, i, size) for i in range(0, len(files), CH)]
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_chunk_job, jobs)):
            if k % 10 == 0:
                print(f"[decode] {split_name} {k}/{len(jobs)}", flush=True)
    np.save(lab_path, labels)
    open(done_flag, "w").close()
    return np.load(path, mmap_mode="r"), labels


if __name__ == "__main__":
    for name in sys.argv[1:] or ["val", "test"]:
        a, l = build_cache(name)
        print(name, a.shape, l.shape, flush=True)
