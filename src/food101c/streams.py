"""Stream protocol shared by every online / label-free experiment.

Protocol A ("val", the first campaign): calibration and all fitting on the
held-out val split (75 images per class of the official train split, never
trained on, 7,575 images, clean).

Protocol B ("testpool", added 2026-12-02 after protocol A): calibration and all
fitting on a fixed pool of clean TEST images that no evaluation stream of seeds
0, 1, 2 ever uses (the complement of the union of the three seeds' test streams,
about 6,400 images). This removes the val/test calibration offset without any
overlap between fitting and evaluation images. The evaluation streams are
identical in both protocols.

Per seed, a split's images are permuted once and laid out as a stream:
  test   : n_clean clean images, then n_shift corrupted images (abrupt shift at
           t = n_clean), disjoint. Same images and order for every corruption
           within a seed (paired design). FOOD_TEST_NSHIFT truncates the shifted
           part (used for the ViT runs); the pool is always defined from the
           full-length streams.
  val    : the same layout on the val split (protocol A fitting).
  testcal: the same layout on the protocol-B pool (protocol B fitting).
Batch methods use batches of 64; the shift falls on a batch boundary.
Sizes can be reduced with FOOD_PILOT=1 (pipeline test only).
"""

import os

import numpy as np

BATCH = 64
PILOT = os.environ.get("FOOD_PILOT", "0") == "1"
POOL_SEEDS = (0, 1, 2)
CFG = {
    "test": {"n": 25250, "n_clean": 1024, "n_shift": 512 if PILOT else 8192, "offset": 10_000},
    "val": {"n": 7575, "n_clean": 512, "n_shift": 512 if PILOT else 4096, "offset": 20_000},
    "testcal": {"n_clean": 512, "n_shift": 512 if PILOT else int(os.environ.get("FOOD_CAL_NSHIFT", "4096")),
                "offset": 30_000},
}


# Second dataset (2026-12-21): CIFAR-100 / CIFAR-100-C. A fixed split of the 10,000 test images
# into a calibration pool P (4,000 images, protocol B fitting) and an evaluation set E (6,000);
# every evaluation stream is drawn from E only, so P is disjoint from every evaluation image.
DATASET = os.environ.get("CP_DATASET", "food101")
if DATASET == "cifar100":
    CFG = {
        "test": {"n": 10000, "n_clean": 1000, "n_shift": 512 if PILOT else 5000, "offset": 10_000},
        "val": {"n": 0, "n_clean": 0, "n_shift": 0, "offset": 20_000},
        "testcal": {"n_clean": 500, "n_shift": 512 if PILOT else 3500, "offset": 30_000},
    }
    _C100_SPLIT = np.random.default_rng(2026).permutation(10000)
    C100_POOL, C100_EVAL = np.sort(_C100_SPLIT[:4000]), np.sort(_C100_SPLIT[4000:])


def base_split(split):
    """Image array / label split behind a stream split."""
    return "test" if split == "testcal" else split


def n_clean(split):
    return CFG[split]["n_clean"]


def _test_streams(seed):
    c = CFG["test"]
    if DATASET == "cifar100":
        perm = C100_EVAL[np.random.default_rng(c["offset"] + seed).permutation(len(C100_EVAL))]
        return perm[:c["n_clean"]], perm[c["n_clean"]:c["n_clean"] + c["n_shift"]]
    perm = np.random.default_rng(c["offset"] + seed).permutation(c["n"])
    return perm[:c["n_clean"]], perm[c["n_clean"]:c["n_clean"] + c["n_shift"]]


def calibration_pool():
    """Protocol-B pool: test indices never used by any test stream of POOL_SEEDS (sorted)."""
    if DATASET == "cifar100":
        return C100_POOL
    used = np.unique(np.concatenate([np.concatenate(_test_streams(s)) for s in POOL_SEEDS]))
    return np.setdiff1d(np.arange(CFG["test"]["n"]), used)


def stream_indices(split, seed):
    """Returns (clean, shift) index arrays into the base split's images."""
    if split == "test":
        clean, shift = _test_streams(seed)
        n = int(os.environ.get("FOOD_TEST_NSHIFT", "0"))
        return clean, (shift[:n] if n > 0 else shift)
    c = CFG[split]
    if split == "testcal":
        pool = calibration_pool()
        perm = pool[np.random.default_rng(c["offset"] + seed).permutation(len(pool))]
    else:
        perm = np.random.default_rng(c["offset"] + seed).permutation(c["n"])
    clean = perm[:c["n_clean"]]
    shift = perm[c["n_clean"]:c["n_clean"] + c["n_shift"]]
    return clean, shift
