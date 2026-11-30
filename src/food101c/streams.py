"""Stream protocol shared by every online / label-free experiment.

Per seed, the split's images are permuted once:
  test: 5,000 clean labeled calibration images, then a stream of 1,024 clean
        images followed by 4,096 corrupted images (abrupt shift at t = 1,024),
        all disjoint. Batch methods use batches of 64, so the shift falls on a
        batch boundary (16 clean batches, 64 shifted batches).
  val : 3,000 calibration, 1,024 clean + 3,072 corrupted stream images.
The same images are used for every corruption within a seed (paired design).
"""

import numpy as np

N_CLEAN = 1024
BATCH = 64
CFG = {
    "test": {"n": 25250, "n_cal": 5000, "n_shift": 4096, "offset": 10_000},
    "val": {"n": 7575, "n_cal": 3000, "n_shift": 3072, "offset": 20_000},
}


def stream_indices(split, seed):
    c = CFG[split]
    perm = np.random.default_rng(c["offset"] + seed).permutation(c["n"])
    cal = perm[:c["n_cal"]]
    clean = perm[c["n_cal"]:c["n_cal"] + N_CLEAN]
    shift = perm[c["n_cal"] + N_CLEAN:c["n_cal"] + N_CLEAN + c["n_shift"]]
    return cal, clean, shift
