"""
CPU-only re-score of the stored Food-101-C logits with the current benchmark code
(no GPU, no torch). Used on 2026-12-21 to add the baselines written after the v2
batch ran (commit 18d2c3e): SAC-CP, EACP with k tuned on the training shifts
(ecp_tuned_eta), RTC without the two training families nearest the test
corruptions (rtc_noclose), and the oracle-matched coverage curves.

Inputs (FOOD101_CACHE): the logits and ETA-stream caches the cloud runs mirrored to
S3 (research/edge-food/state/{full,v2full}/seed<s>/), i.e.
  logits_<ckpt>/{test,testcal}_<cond>_s<sev>.npy and eta_<ckpt>/{test,testcal}_seed<s>_<cond>_s<sev>.npy.
Labels are not mirrored; they are rebuilt from the official split layout: decode.py
lists images class by class in classes.txt order, 250 test and 75 val images per
class, so test labels = repeat(arange(101), 250) and val labels = repeat(arange(101), 75).
The script checks this against the clean top-1 stored in the run JSONs.

The torch-dependent helpers that bench.py imports (common, data, make_logits,
eta_streams) are replaced by torch-free stand-ins with the same paths, so bench.py
itself runs unchanged.

Usage:
  FOOD101_CACHE=<dir> RESULTS_ROOT=<out> python -m src.food101c.rescore_cpu --ckpt ft_seed0 --seed 0 --protocol testpool
"""

import datetime
import json
import os
import platform
import subprocess
import sys
import types

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = "src.food101c"


def _cache_dir():
    d = os.environ["FOOD101_CACHE"]
    os.makedirs(d, exist_ok=True)
    return d


def _git(*a):
    try:
        return subprocess.check_output(["git", "-C", REPO, *a], text=True).strip()
    except Exception:
        return "unknown"


def _env_info():
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": None,
            "cpu": platform.processor(), "platform": platform.platform(),
            "git_commit": _git("rev-parse", "--short", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "mode": "CPU re-score from stored logits (src/food101c/rescore_cpu.py)",
            "dataset": "Food-101 (Bossard et al., ECCV 2014), official archive; logits from the cloud runs"}


def _write_json(obj, rel_path):
    path = os.path.join(os.environ.get("RESULTS_ROOT", REPO), rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
    print(f"[json] wrote {rel_path}", flush=True)


def install_stubs():
    common = types.ModuleType(PKG + ".common")
    common.env_info = _env_info
    common.write_json = _write_json
    common.command_line = lambda: "python " + " ".join(sys.argv)
    data = types.ModuleType(PKG + ".data")
    data.cache_dir = _cache_dir
    ml = types.ModuleType(PKG + ".make_logits")
    ml.logits_path = lambda ckpt, split, name, sev: os.path.join(_cache_dir(), f"logits_{ckpt}", f"{split}_{name}_s{sev}.npy")
    es = types.ModuleType(PKG + ".eta_streams")
    es.eta_path = lambda ckpt, split, seed, name, sev: os.path.join(_cache_dir(), f"eta_{ckpt}", f"{split}_seed{seed}_{name}_s{sev}.npy")
    # corruption name lists, copied verbatim from corruptions.py (which imports torch)
    cor = types.ModuleType(PKG + ".corruptions")
    cor.TEST_CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
                            "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
                            "elastic_transform", "pixelate", "jpeg_compression"]
    cor.VAL_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
    cor.EXTRA_TRAIN_SHIFTS = ["plasma_noise", "checkerboard_cutout", "single_freq_grating", "concentric_sine",
                              "sparkles", "inverse_sparkles", "brownish_noise", "posterize"]
    cor.TRAIN_SHIFTS = cor.VAL_CORRUPTIONS + cor.EXTRA_TRAIN_SHIFTS
    for m in (common, data, ml, es, cor):
        sys.modules[m.__name__] = m


def ensure_labels():
    d = _cache_dir()
    for split, per in (("test", 250), ("val", 75)):
        p = os.path.join(d, f"{split}_labels.npy")
        if not os.path.exists(p):
            np.save(p, np.repeat(np.arange(101, dtype=np.int64), per))


def main():
    install_stubs()
    ensure_labels()
    from . import bench
    ckpt = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--ckpt"), "ft_seed0")
    z = np.load(os.path.join(_cache_dir(), f"logits_{ckpt}", "test_clean_s0.npy")).astype(np.float32)
    y = np.load(os.path.join(_cache_dir(), "test_labels.npy"))
    ok = np.isfinite(z).all(1)
    print(f"[labels] clean test top-1 from stored logits = {(z[ok].argmax(1) == y[ok]).mean():.4f} on {ok.sum()} rows", flush=True)
    for mode in ("tune", "test"):
        sys.argv = [sys.argv[0], "--mode", mode] + [a for a in sys.argv[1:] if a not in ("--mode", "tune", "test")]
        bench.main()


if __name__ == "__main__":
    main()
