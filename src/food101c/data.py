"""
Food-101 data access (official ETH Zurich archive, extracted under
$FOOD101_ROOT, default ../../data/food-101/food-101 relative to the repository).

Splits used throughout this study:
  * train_sub : official train minus a held-out validation split
                (75 images per class, seeded, 7,575 images)
  * val       : that held-out validation split (all model and method choices)
  * test      : official test split (25,250 images), touched once per final model

Decoding lives in the torch-free module decode.py; this module adds the torch
side (datasets, normalization).
"""

import numpy as np
import torch

from .decode import (VAL_PER_CLASS, SPLIT_SEED, build_cache, cache_dir, classes,  # noqa: F401
                     food_root, load_eval_image, splits)


class EvalImages(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return torch.from_numpy(load_eval_image(self.files[i])), i


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize(x):
    """x float [B,3,H,W] in [0,1] -> ImageNet-normalized."""
    m = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s
