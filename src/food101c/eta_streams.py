"""
In-house ETA test-time adaptation (Niu et al., ICML 2022: EATA without the
Fisher anti-forgetting term), the adaptation used by EACP (Kasa et al., arXiv
2406.01416v2; their code wraps EATA with SGD lr 0.00025, momentum 0.9,
batch 64, d_margin 0.05, e_margin = 0.4 ln K).

Per (seed, condition) stream (src/food101c/streams.py) the source model is
reset, put in train mode (BatchNorm uses test-batch statistics), only BN affine
parameters are trainable, and each batch of 64 is (1) predicted with the
current parameters (these logits are saved and later turned into sets by EACP
and by PMC+ETA) and (2) used for one weighted-entropy SGD step on the
reliable, non-redundant samples:
    keep_1 = {H(x) < e_margin}
    keep_2 = {|cos(p(x), m)| < d_margin} within keep_1, m = EMA(0.9) of kept probabilities
    loss   = mean_{keep} H(x) * exp(-(H(x) - e_margin))
Logits are stored float16 in the cache directory (not committed).

Usage: python -m src.food101c.eta_streams --ckpt ft_seed0 --split test --seeds 0 1 2
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data
from .common import GpuLock, command_line, env_info, write_json
from .corruptions import TEST_CORRUPTIONS, VAL_CORRUPTIONS, corrupt
from .make_logits import BASE_SEED, load_model
from .streams import BATCH, stream_indices


def configure_eta(model):
    model.train()
    model.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            params += [m.weight, m.bias]
    return params


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def run_stream(model0_state, make_model, imgs_fn, n_batches, device, lr=0.00025, e_margin=None, d_margin=0.05):
    model = make_model()
    model.load_state_dict(model0_state)
    params = configure_eta(model)
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    K = 101
    e_margin = 0.4 * math.log(K) if e_margin is None else e_margin
    m_probs = None
    outs = []
    n_upd = 0
    for b in range(n_batches):
        x = imgs_fn(b)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        outs.append(logits.detach().cpu().numpy().astype(np.float16))
        ent = softmax_entropy(logits)
        ids1 = torch.where(ent < e_margin)[0]
        sel = ids1
        probs1 = logits[ids1].softmax(1).detach()
        if m_probs is not None and len(ids1) > 0:
            cos = F.cosine_similarity(m_probs[None], probs1, dim=1)
            ids2 = torch.where(cos.abs() < d_margin)[0]
            sel = ids1[ids2]
            new = probs1[ids2]
        else:
            new = probs1
        if len(new) > 0:
            m_probs = new.mean(0) if m_probs is None else 0.9 * m_probs + 0.1 * new.mean(0)
        if len(sel) > 0:
            e = ent[sel]
            coeff = torch.exp(-(e.detach() - e_margin))
            loss = (e * coeff).mean()
            loss.backward()
            opt.step()
            n_upd += 1
        opt.zero_grad(set_to_none=True)
    return np.concatenate(outs), n_upd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conditions", nargs="*", default=None, help="e.g. gaussian_noise:5")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    arr, y = data.build_cache(args.split)
    odir = os.path.join(data.cache_dir(), f"eta_{args.ckpt}")
    os.makedirs(odir, exist_ok=True)
    cs = TEST_CORRUPTIONS if args.split == "test" else VAL_CORRUPTIONS
    conds = [(c, s) for c in cs for s in range(1, 6)]
    if args.conditions:
        conds = [(c.split(":")[0], int(c.split(":")[1])) for c in args.conditions]
    log = {}
    t0 = time.time()
    with GpuLock():
        src = load_model(args.ckpt, "cpu")
        state = {k: v.clone() for k, v in src.state_dict().items()}

        def make_model():
            m = load_model(args.ckpt, device)
            return m

        for seed in args.seeds:
            _, clean, shift = stream_indices(args.split, seed)
            idx = np.concatenate([clean, shift])
            n_clean = len(clean)
            for name, sev in conds:
                fn = os.path.join(odir, f"{args.split}_seed{seed}_{name}_s{sev}.npy")
                if os.path.exists(fn):
                    continue
                t1 = time.time()

                def imgs_fn(b):
                    ii = idx[b * BATCH:(b + 1) * BATCH]
                    order = np.argsort(ii)
                    x = np.empty((len(ii), 3, 224, 224), dtype=np.uint8)
                    x[order] = arr[ii[order]]
                    x = torch.from_numpy(x).to(device).float() / 255.0
                    pos = np.arange(b * BATCH, b * BATCH + len(ii))
                    sh = pos >= n_clean
                    if sh.any():
                        xs = corrupt(x[torch.from_numpy(sh).to(device)], name, sev, ii[sh], BASE_SEED)
                        x[torch.from_numpy(sh).to(device)] = xs
                    return data.normalize(x).to(memory_format=torch.channels_last)

                lg, n_upd = run_stream(state, make_model, imgs_fn, len(idx) // BATCH, device)
                np.save(fn, lg)
                acc_shift = float((lg[n_clean:].astype(np.float32).argmax(1) == y[shift]).mean())
                log[f"seed{seed}/{name}/s{sev}"] = {"shift_top1": acc_shift, "updates": n_upd, "secs": time.time() - t1}
                print(f"[eta] seed {seed} {name} s{sev}: shifted top1 {acc_shift*100:.2f}% "
                      f"updates {n_upd} ({time.time()-t1:.0f}s)", flush=True)
    if log:
        write_json({"experiment": f"eta_streams_{args.split}_{args.ckpt}", "tag": "MEASURED",
                    "command": command_line(), "environment": env_info(), "streams": log,
                    "runtime_s": time.time() - t0},
                   f"results/food101c/eta_streams_{args.split}_{args.ckpt}_seeds{'-'.join(map(str, args.seeds))}.json")


if __name__ == "__main__":
    main()
