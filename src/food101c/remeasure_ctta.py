"""
Goal 1a: re-measure the C-TTA drift experiment of EVIDENCE.md section 7.3 with
the corrected update sign, under the same protocol as the original campaign:

  * frozen torchvision ResNet-50 IMAGENET1K_V2 + linear head trained head-only
    (SGD lr 0.5, momentum 0.9, wd 1e-4, cosine, 12 epochs, batch 256, seed 42)
  * calibration: 5,050 test images (rng seed 42 permutation), eval: other 20,200
  * drift stream: eval set at the ORIGINAL ad-hoc Gaussian noise severities
    sigma in {0.08, 0.16, 0.28} (added before normalization, per-batch generator
    reseeded with 42 + severity, exactly as src/measure_food101_conformal.py),
    concatenated s1 -> s2 -> s3 (60,600 steps)
  * methods: static, legacy tracker (wrong sign, for parity), corrected tracker
    (gamma sweep as in the original), ACI, DtACI.

Stream seeds 0..4 shuffle the order of images inside each severity block
(seed "orig" keeps the original order).

Usage: python -m src.food101c.remeasure_ctta
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import data
from . import conformal_online as co
from .common import GpuLock, command_line, env_info, resnet50, write_json

SEED = 42
ALPHA = 0.10
GAMMAS = [0.005, 0.01, 0.02, 0.05]


def train_head_old_recipe(X, y, device):
    torch.manual_seed(SEED)
    head = nn.Linear(2048, 101).to(device)
    opt = torch.optim.SGD(head.parameters(), lr=0.5, momentum=0.9, weight_decay=1e-4)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(SEED)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=256, shuffle=True, generator=g)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            lossf(head(xb.to(device)), yb.to(device)).backward()
            opt.step()
        sched.step()
    return head.eval()


def legacy_tracker(p_true, q0, alpha, gamma):
    """The pre-fix update q += gamma (alpha - err), clipped to [0.05, 0.99]."""
    S, T = p_true.shape
    q = np.full(S, float(q0))
    out = np.empty((S, T))
    for t in range(T):
        out[:, t] = q
        err = (p_true[:, t] < 1.0 - q).astype(np.float64)
        q = np.clip(q + gamma * (alpha - err), 0.05, 0.99)
    return out


def main():
    device = "cuda"
    t0 = time.time()
    z = np.load(os.path.join(data.cache_dir(), "frozen_feats.npz"))
    test_arr, yte = data.build_cache("test")
    with GpuLock():
        head = train_head_old_recipe(z["trV2"], z["ytr"], device)
        with torch.no_grad():
            logits_clean = head(torch.tensor(z["teV2"], device=device)).cpu().numpy()
        top1 = float((logits_clean.argmax(1) == yte).mean())
        print(f"[head] old-recipe head top1 {top1*100:.2f}%", flush=True)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(yte))
        cal_idx, ev_idx = perm[:5050], perm[5050:]
        bb = resnet50("V2", num_classes=None)
        bb.fc = nn.Identity()
        bb = bb.eval().to(device)
        sev_logits = []
        with torch.no_grad():
            for sev, sigma in [(1, 0.08), (2, 0.16), (3, 0.28)]:
                out = []
                for i in range(0, len(ev_idx), 128):
                    idx = ev_idx[i:i + 128]
                    x = torch.from_numpy(np.ascontiguousarray(test_arr[np.sort(idx)][np.argsort(np.argsort(idx))])).float() / 255.0
                    g = torch.Generator().manual_seed(SEED + sev)
                    x = x + torch.randn(x.shape, generator=g) * sigma
                    xb = data.normalize(x.to(device))
                    out.append(head(bb(xb)).cpu().numpy())
                sev_logits.append(np.concatenate(out))
                print(f"[stream] severity {sev} done", flush=True)
    probs_cal = co.softmax(logits_clean[cal_idx])
    cal_scores = 1.0 - probs_cal[np.arange(len(cal_idx)), yte[cal_idx]]
    q_hat = co.conformal_quantile(cal_scores, ALPHA)
    p_clean_ev = co.softmax(logits_clean[ev_idx])
    clean_cov = float(co.covered(p_clean_ev[np.arange(len(ev_idx)), yte[ev_idx]], q_hat).mean())
    y_ev = yte[ev_idx]
    sev_probs = [co.softmax(l) for l in sev_logits]

    results = {}
    stream_seeds = ["orig", 0, 1, 2, 3, 4]
    for ss in stream_seeds:
        n = len(ev_idx)
        if ss == "orig":
            orders = [np.arange(n)] * 3
        else:
            r = np.random.default_rng(1000 + ss)
            orders = [r.permutation(n) for _ in range(3)]
        P = np.concatenate([sev_probs[k][orders[k]] for k in range(3)])
        Y = np.concatenate([y_ev[orders[k]] for k in range(3)])
        pt = P[np.arange(len(Y)), Y][None, :]
        T = pt.shape[1]
        methods = {"static": co.run_static(pt, q_hat)}
        for g in GAMMAS:
            methods[f"legacy_wrong_sign_g{g}"] = legacy_tracker(pt, q_hat, ALPHA, g)
            methods[f"qtrack_fixed_g{g}"] = co.run_qtrack(pt, q_hat, ALPHA, g)
            methods[f"aci_g{g}"] = co.run_aci(pt, cal_scores, ALPHA, g)
        methods["dtaci_I100"] = co.run_dtaci(pt, cal_scores, ALPHA, I=100)
        res = {}
        for name, q in methods.items():
            cov = co.covered(pt[0], q[0])
            size = co.set_sizes(P, q[0])
            res[name] = {
                "overall_coverage": float(cov.mean()),
                "severe_third_coverage": float(cov[2 * T // 3:].mean()),
                "per_severity_coverage": [float(cov[k * T // 3:(k + 1) * T // 3].mean()) for k in range(3)],
                "mean_set_size": float(size.mean()),
                "severe_third_set_size": float(size[2 * T // 3:].mean()),
                "final_q": float(q[0, -1]) if np.isfinite(q[0, -1]) else str(q[0, -1]),
            }
        results[str(ss)] = res
        print(f"[seed {ss}] static {res['static']['overall_coverage']*100:.2f}% | fixed g0.01 "
              f"{res['qtrack_fixed_g0.01']['overall_coverage']*100:.2f}% (severe {res['qtrack_fixed_g0.01']['severe_third_coverage']*100:.2f}%, "
              f"size {res['qtrack_fixed_g0.01']['mean_set_size']:.2f}) | legacy {res['legacy_wrong_sign_g0.01']['overall_coverage']*100:.2f}%", flush=True)

    seeds_num = [str(s) for s in stream_seeds if s != "orig"]
    summary = {}
    for name in results["orig"]:
        for key in ["overall_coverage", "severe_third_coverage", "mean_set_size", "severe_third_set_size"]:
            vals = [results[s][name][key] for s in seeds_num]
            summary.setdefault(name, {})[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "seeds": vals}
    write_json({
        "experiment": "goal1a_ctta_sign_fix_remeasure",
        "tag": "MEASURED",
        "command": command_line(),
        "environment": env_info(),
        "protocol": __doc__,
        "alpha": ALPHA,
        "head_top1_clean": top1,
        "q_hat": q_hat,
        "clean_eval_coverage": clean_cov,
        "stream_steps": int(3 * len(ev_idx)),
        "per_stream_seed": results,
        "summary_seeds_0_4": summary,
        "prior_reported": {"static_overall": 0.4549, "static_severe_third": 0.1879,
                           "legacy_ctta_overall": 0.2760, "legacy_ctta_severe_third": 0.0787},
        "runtime_s": time.time() - t0,
    }, "results/food101c/goal1a_ctta_remeasure.json")


if __name__ == "__main__":
    main()
