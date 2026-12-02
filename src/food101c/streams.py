"""Stream protocol shared by every online / label-free experiment.

Calibration data for every method is the held-out val split (75 images per class
of the official train split, never trained on, 7,575 images, clean).

Per seed, a split's images are permuted once and laid out as a stream:
  test: n_clean clean images, then n_shift corrupted images (abrupt shift at
        t = n_clean), disjoint. The same images and order are used for every
        corruption within a seed (paired design).
  val : the same layout on the val split; used only to fit and select the
        label-free estimators on the training-only shift families.
Batch methods use batches of 64; the shift falls on a batch boundary.
Sizes can be reduced with FOOD_PILOT=1 (pipeline test only).
"""

import os

import numpy as np

BATCH = 64
PILOT = os.environ.get("FOOD_PILOT", "0") == "1"
CFG = {
    "test": {"n": 25250, "n_clean": 1024, "n_shift": 512 if PILOT else 8192, "offset": 10_000},
    "val": {"n": 7575, "n_clean": 512, "n_shift": 512 if PILOT else 4096, "offset": 20_000},
}


def n_clean(split):
    return CFG[split]["n_clean"]


def stream_indices(split, seed):
    """Returns (clean, shift) index arrays into the split."""
    c = CFG[split]
    perm = np.random.default_rng(c["offset"] + seed).permutation(c["n"])
    clean = perm[:c["n_clean"]]
    shift = perm[c["n_clean"]:c["n_clean"] + c["n_shift"]]
    return clean, shift
