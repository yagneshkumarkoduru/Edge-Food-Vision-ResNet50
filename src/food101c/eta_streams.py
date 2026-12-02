"""
In-house ETA test-time adaptation (Niu et al., ICML 2022: EATA without the
Fisher anti-forgetting term), the adaptation used by EACP (Kasa et al., UAI 2025,
arXiv 2406.01416v2). Hyperparameters follow the official EACP code
(github.com/uoguelph-mlrg/EaCP, main.py and TTA/eata.py): SGD lr 0.00025,
momentum 0.9, no weight decay, batch 64, d_margin 0.05, e_margin = 0.4 ln K
(K = 101 here), only BatchNorm affine parameters trainable, BatchNorm always uses
test-batch statistics.

Per batch (official order): forward, filter, one weighted-entropy SGD step, then
forward AGAIN with the updated parameters; the second forward's logits are the
model output used for prediction sets (EACP, ETA+SplitCP, and our method on
ETA logits all consume exactly these logits).
    keep_1 = {H(x) < e_margin}
    keep_2 = {|cos(p(x), m)| < d_margin} within keep_1, m = EMA(0.9) of kept probabilities
    loss   = mean_{keep} H(x) * exp(-(H(x) - e_margin))

The model is reset to the source checkpoint at the start of every
(seed, condition) stream (src/food101c/streams.py: clean prefix, then shift).
Logits are stored float16 in the cache directory (not committed).

Usage: python -m src.food101c.eta_streams --ckpt ft_seed0 --split test --seeds 0
"""

import argparse
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data
from .common import command_line, env_info, write_json
from .corruptions import corrupt
from .make_logits import BASE_SEED, conditions, load_batch, load_model
from .streams import BATCH, base_split, stream_indices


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
        elif isinstance(m, nn.LayerNorm):     # transformers (official EATA code: LayerNorm affine params)
            m.requires_grad_(True)
            params += [m.weight, m.bias]
    return params


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def run_stream(base, imgs_fn, n_batches, lr=0.00025, e_margin=None, d_margin=0.05, K=101, proxy_fn=None):
    model = copy.deepcopy(base)   # fresh source model for every stream
    proxies = []
    params = configure_eta(model)
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)   # fp16 autocast; gradients unscaled before the SGD step
    e_margin = 0.4 * math.log(K) if e_margin is None else e_margin
    m_probs = None
    outs = []
    n_sel = 0
    for b in range(n_batches):
        x = imgs_fn(b)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits = logits.float()
        ent = softmax_entropy(logits)
        ids1 = torch.where(ent < e_margin)[0]
        probs1 = logits[ids1].softmax(1).detach()
        if m_probs is not None:
            cos = F.cosine_similarity(m_probs[None], probs1, dim=1)
            ids2 = torch.where(cos.abs() < d_margin)[0]
        else:
            ids2 = torch.arange(len(ids1), device=logits.device)
        sel = ids1[ids2]
        new = probs1[ids2]
        if len(new) > 0:
            m_probs = new.mean(0) if m_probs is None else 0.9 * m_probs + 0.1 * new.mean(0)
        if len(sel) > 0:
            e = ent[sel]
            coeff = torch.exp(-(e.detach() - e_margin))
            loss = (e * coeff).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            n_sel += int(len(sel))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out2 = model(x).float()
        outs.append(out2.cpu().numpy().astype(np.float16))
        if proxy_fn is not None:
            with torch.no_grad():
                proxies.append(proxy_fn(model, x, b))
    if proxy_fn is not None:
        return np.concatenate(outs), n_sel, np.concatenate(proxies)
    return np.concatenate(outs), n_sel


def eta_path(ckpt, split, seed, name, sev):
    return os.path.join(data.cache_dir(), f"eta_{ckpt}", f"{split}_seed{seed}_{name}_s{sev}.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ft_seed0")
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--conditions", nargs="*", default=None, help="e.g. gaussian_noise:5")
    ap.add_argument("--proxy", action="store_true",
                    help="also run the rotation proxy pass with the adapted model; outputs go to eta_<ckpt>_pfc")
    args = ap.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    arr, y = data.build_cache(base_split(args.split))
    out_ck = args.ckpt + ("_pfc" if args.proxy else "")
    os.makedirs(os.path.join(data.cache_dir(), f"eta_{out_ck}"), exist_ok=True)
    conds = conditions(args.split)          # clean control stream included
    if args.conditions:
        conds = [(c.split(":")[0], int(c.split(":")[1])) for c in args.conditions]
    log = {}
    t0 = time.time()
    base = load_model(args.ckpt, device)
    for seed in args.seeds:
        clean, shift = stream_indices(args.split, seed)
        idx = np.concatenate([clean, shift])
        n_clean = len(clean)
        for name, sev in conds:
            fn = eta_path(out_ck, args.split, seed, name, sev)
            if os.path.exists(fn):
                continue
            t1 = time.time()

            def imgs_fn(b):
                ii = idx[b * BATCH:(b + 1) * BATCH]
                x = load_batch(arr, ii, device)
                pos = np.arange(b * BATCH, b * BATCH + len(ii))
                sh = pos >= n_clean
                if sh.any():
                    m = torch.from_numpy(sh).to(device)
                    x[m] = corrupt(x[m], name, sev, ii[sh], BASE_SEED)
                return data.normalize(x).to(memory_format=torch.channels_last)

            if args.proxy:
                from .proxy import FeatureTap, load_rot_head, rotate, rotation_labels
                head = load_rot_head(args.ckpt, device)

                def proxy_fn(model, x, b, name=name, sev=sev):
                    ii = idx[b * BATCH:(b + 1) * BATCH]
                    pos = np.arange(b * BATCH, b * BATCH + len(ii))
                    r = np.where(pos >= n_clean, rotation_labels(name, sev, ii), rotation_labels("clean", 0, ii))
                    tap = FeatureTap(model)
                    with torch.autocast("cuda", dtype=torch.float16):
                        model(rotate(x, r).contiguous(memory_format=torch.channels_last))
                    pr = torch.softmax(head(tap.feat.float()), 1).cpu().numpy().astype(np.float16)
                    tap.remove()
                    return pr

                lg, n_sel, prx = run_stream(base, imgs_fn, len(idx) // BATCH, proxy_fn=proxy_fn)
                np.save(fn.replace(".npy", "_proxy.tmp.npy"), prx)
                os.replace(fn.replace(".npy", "_proxy.tmp.npy"), fn.replace(".npy", "_proxy.npy"))
            else:
                lg, n_sel = run_stream(base, imgs_fn, len(idx) // BATCH)
            np.save(fn + ".tmp.npy", lg)
            os.replace(fn + ".tmp.npy", fn)
            acc_shift = float((lg[n_clean:].astype(np.float32).argmax(1) == y[shift]).mean())
            log[f"seed{seed}/{name}/s{sev}"] = {"shift_top1": acc_shift, "selected_samples": n_sel,
                                                "secs": time.time() - t1}
            print(f"[eta] {args.split} seed {seed} {name} s{sev}: shifted top1 {acc_shift*100:.2f}% "
                  f"selected {n_sel} ({time.time()-t1:.0f}s)", flush=True)
    if log:
        write_json({"experiment": f"eta_streams_{args.split}_{args.ckpt}", "tag": "MEASURED",
                    "command": command_line(), "environment": env_info(), "streams": log,
                    "runtime_s": time.time() - t0},
                   f"results/food101c/eta_streams_{args.split}_{out_ck}_seeds{'-'.join(map(str, args.seeds))}.json")


if __name__ == "__main__":
    main()
