"""Shared helpers: environment record, GPU lock, JSON writing, model builders."""

import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOCK = os.environ.get("GPU_LOCK", os.path.abspath(os.path.join(REPO, "..", "..", "gpu.lock")))
TASK = "food-cp"


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def git_dirty():
    try:
        out = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"], text=True)
        return bool(out.strip())
    except Exception:
        return None


def env_info():
    cpu = platform.processor()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": cpu,
        "cpu_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "dataset": "Food-101 (Bossard et al., ECCV 2014), official archive food-101.tar.gz from data.vision.ee.ethz.ch, "
                   "Content-Length 4996278331, Last-Modified 2014-07-09",
    }


def command_line():
    args = [os.path.relpath(a, REPO) if os.path.isabs(a) and a.startswith(REPO) else a for a in sys.argv]
    return "python " + " ".join(args)


def write_json(obj, rel_path):
    path = os.path.join(os.environ.get("RESULTS_ROOT", REPO), rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
    print(f"[json] wrote {rel_path}", flush=True)


class GpuLock:
    """Cooperative lock file shared by all research agents on this machine."""

    def __init__(self, poll_s=300):
        self.poll_s = poll_s
        self.owned = False

    def __enter__(self):
        while True:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, TASK.encode())
                os.close(fd)
                self.owned = True
                return self
            except FileExistsError:
                try:
                    with open(LOCK) as f:
                        if f.read().strip() == TASK:
                            return self   # already held by this task (nested use)
                except Exception:
                    pass
                print(f"[lock] GPU busy ({LOCK}); waiting {self.poll_s}s", flush=True)
                time.sleep(self.poll_s)

    def __exit__(self, *a):
        if self.owned and os.path.exists(LOCK):
            os.remove(LOCK)


def build_model(arch="resnet50", pretrained=True, num_classes=101):
    """resnet50 (torchvision IMAGENET1K_V2) or vit_b_16 (torchvision IMAGENET1K_V1), new 101-way head."""
    if arch == "resnet50":
        return resnet50("V2" if pretrained else None, num_classes)
    if arch == "vit_b_16":
        w = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.vit_b_16(weights=w)
        net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
        return net
    raise ValueError(arch)


def arch_of(ckpt):
    return "vit_b_16" if "vit" in ckpt else "resnet50"


def resnet50(weights="V2", num_classes=101):
    w = {"V1": torchvision.models.ResNet50_Weights.IMAGENET1K_V1,
         "V2": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
         None: None}[weights]
    net = torchvision.models.resnet50(weights=w)
    if num_classes is not None:
        net.fc = nn.Linear(2048, num_classes)
    return net
