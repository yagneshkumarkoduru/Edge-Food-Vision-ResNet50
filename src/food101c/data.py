"""
Food-101 data access (official ETH Zurich archive, extracted under
$FOOD101_ROOT, default ../data/food-101 relative to the repository parent).

Splits used throughout this study:
  * train_sub : official train minus a held-out validation split
                (75 images per class, seeded, 7,575 images)
  * val       : that held-out validation split (all model and method choices)
  * test      : official test split (25,250 images), touched once per final model

Images for evaluation are preprocessed once (shorter side 256, bilinear with
antialiasing, center crop 224) and cached as uint8 arrays [N, 3, 224, 224]
outside the repository.
"""

import json
import os

import numpy as np
import torch
from PIL import Image

VAL_PER_CLASS = 75
SPLIT_SEED = 20261201


def food_root():
    root = os.environ.get("FOOD101_ROOT")
    if root:
        return root
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    # worktrees live at <Research>/worktrees/<name>; data at <Research>/data/food-101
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
    cls = classes()
    files, labels = [], []
    for ci, c in enumerate(cls):
        for rel in d[c]:
            files.append(os.path.join(food_root(), "images", rel + ".jpg"))
            labels.append(ci)
    return files, np.array(labels, dtype=np.int64)


def splits():
    """Returns dict name -> (files, labels) for train_sub, val, train_full, test."""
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
    """Shorter side -> 256 (bilinear, antialiased), center crop 224, uint8 CHW."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = resize / min(w, h)
    nw, nh = max(resize, round(w * s)), max(resize, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR, reducing_gap=None)
    left, top = (nw - size) // 2, (nh - size) // 2
    im = im.crop((left, top, left + size, top + size))
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


class EvalImages(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return torch.from_numpy(load_eval_image(self.files[i])), i


def build_cache(split_name, workers=12):
    """Decode a split once into a uint8 memmap [N,3,224,224]; returns (memmap, labels)."""
    files, labels = splits()[split_name]
    path = os.path.join(cache_dir(), f"{split_name}_224_u8.npy")
    lab_path = os.path.join(cache_dir(), f"{split_name}_labels.npy")
    done_flag = path + ".done"
    if os.path.exists(done_flag):
        return np.load(path, mmap_mode="r"), np.load(lab_path)
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(files), 3, 224, 224))
    dl = torch.utils.data.DataLoader(EvalImages(files), batch_size=256, num_workers=workers)
    for x, idx in dl:
        arr[idx.numpy()] = x.numpy()
    arr.flush()
    np.save(lab_path, labels)
    open(done_flag, "w").close()
    return np.load(path, mmap_mode="r"), labels


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize(x):
    """x float [B,3,H,W] in [0,1] -> ImageNet-normalized."""
    m = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["val", "test"]:
        a, l = build_cache(name)
        print(name, a.shape, l.shape, flush=True)
