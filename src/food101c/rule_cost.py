"""
CPU cost of each label-free threshold rule on top of the classifier (numpy, single process).

The rules see only the softmax outputs, so their cost does not depend on the image model. The
script times every rule on one stream of 9,216 outputs with K = 101 classes (the Food-101-C stream
length) in batches of 64, and reports microseconds per image and the state each rule must keep
between batches. The softmax values are synthetic (MEASURED timing, SYNTHETIC inputs): the cost of
these rules does not depend on the values. Window W = 1024 for every windowed rule (the largest
window RTC selects). Not included: the cost of the network itself and of ETA, measured separately
(src/cifar100c/run.py, cost probe).

Usage: python -m src.food101c.rule_cost   (writes results/food101c/rule_cost.json)
"""

import json
import os
import platform
import time

import numpy as np

from . import labelfree as lf

T, K, B, W = 9216, 101, 64, 1024


def timed(fn, reps=3):
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def main():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(T, K)) * 2.0
    P = lf.softmax(z)
    Pc = lf.softmax(rng.normal(size=(6439, K)) * 3.0)
    yc = rng.integers(0, K, 6439)
    ptc = Pc[np.arange(6439), yc]
    tau_D = lf.split_tau(ptc, 0.1)
    t_atc = lf.atc_threshold(Pc, yc)
    # fitted-model stand-ins with the right shapes (coefficients do not change the cost)
    rtc = lf.RTCMSE(tau_D, t_atc, 0.1, W, 0.5)
    F = rtc.features(P)
    rtc.mu, rtc.sd, rtc.beta = F.mean(0), F.std(0) + 1e-6, rng.normal(size=F.shape[1] + 1) * 0.1
    dcr = lf.RegressedThresholdBaseline("dcr", tau_D, float(Pc.max(1).mean()), W)
    chr_ = lf.RegressedThresholdBaseline("chr-", tau_D, float(Pc.max(1).mean()), W)
    for b in (dcr, chr_):
        f = b.features(P)
        b.reg = lf.MLPReg(iters=1).fit(f, rng.uniform(0.01, 0.2, len(f)), np.ones(len(f)))
    sets = lambda tau: lf.eval_sets(P, np.zeros(T, int), tau)      # forming the sets (shared by all)
    rules = {
        "split CP": (lambda: np.full(T, tau_D), "1 threshold", 8),
        "ECP / EACP (batch entropy quantile)": (lambda: lf.ecp_tau(P, tau_D, 0.1, B, 2), "none between batches", 8),
        "QTC (window max-prob quantile)": (lambda: lf.qtc_tau(P, Pc, ptc, 0.1, B, W), "W max-probs + sorted calibration scores", 4 * W + 8 * 6439),
        "DCR (window mean confidence + MLP)": (lambda: dcr.tau(P), "W max-probs + MLP (8,513 weights)", 4 * W + 4 * 8513),
        "CHR- (window histogram + MLP)": (lambda: chr_.tau(P), "W max-probs + MLP (9,665 weights)", 4 * W + 4 * 9665),
        "Weighted CP (logistic domain classifier, refit every 4 batches)": (lambda: lf.wcp_tau(P, Pc, ptc, 0.1, B, W), "W feature rows + 2,048 calibration rows", 4 * 11 * (W + 6439)),
        "RTC-FC (six window statistics + linear map, margin)": (lambda: rtc.tau(P), "W x 22 floats (top-20 probs, entropy, max-prob) + 19 coefficients", 4 * W * 22 + 8 * 19),
    }
    t_sets = timed(lambda: sets(np.full(T, tau_D)))
    out = {"experiment": "rule_cost", "tag": "MEASURED timing on SYNTHETIC softmax inputs",
           "stream": {"T": T, "K": K, "batch": B, "window": W}, "cpu": platform.processor(),
           "platform": platform.platform(), "numpy": np.__version__,
           "set_formation_us_per_image": 1e6 * t_sets / T, "rules": {}}
    for name, (fn, state, nbytes) in rules.items():
        t = timed(fn)
        out["rules"][name] = {"threshold_us_per_image": 1e6 * t / T, "state": state, "state_bytes": int(nbytes)}
        print(f"{name:66s} {1e6 * t / T:8.1f} us/img  state {nbytes / 1024:7.1f} KiB", flush=True)
    print(f"set formation (all rules) {1e6 * t_sets / T:.1f} us/img")
    os.makedirs("results/food101c", exist_ok=True)
    with open("results/food101c/rule_cost.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
