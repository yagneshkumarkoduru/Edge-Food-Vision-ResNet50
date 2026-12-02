# Edge Food Vision: label-free conformal prediction under corruption, and INT8 deployment

**Research project | prediction sets that keep their coverage on an edge vision model when images degrade**

[![CI](https://github.com/yagneshkumarkoduru/Edge-Food-Vision-ResNet50/actions/workflows/ci.yml/badge.svg)](https://github.com/yagneshkumarkoduru/Edge-Food-Vision-ResNet50/actions)
[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Every number in this README comes from an executed run; the provenance register
(MEASURED / SIMULATION / MODEL) is [`EVIDENCE.md`](EVIDENCE.md). Older drafts in
`docs/` (the TNNLS manuscript, the martingale-proof notes, the PAQ figures) predate
the measurements and are not evidence; where they disagree with EVIDENCE.md, EVIDENCE.md holds.

## 1. What is here, and what is ours

- **Food-101-C benchmark** (`src/food101c/`): the 15 ImageNet-C corruptions x 5
  severities re-implemented in-house on Food-101, streams with an abrupt shift,
  3 seeds, calibration either on a held-out val split (protocol A) or on a clean
  test pool that no evaluation image is drawn from (protocol B).
- **Published methods, implemented as baselines (not ours):** split CP, ETA
  test-time adaptation, ECP / EACP, weighted CP, ACI, DtACI, quantile tracking,
  QTC and its regression baselines (Yilmaz and Heckel), SAC (Salvador et al.)
  adapted to conformal.
- **RTC (ours, incremental):** a label-free threshold from a conservative quantile
  regression on unlabeled output statistics. The core idea has prior art
  (Yilmaz and Heckel 2022, Salvador et al. 2021); the increment and its ablations
  are documented in EVIDENCE.md sections 8.7 and 8.8. RTC has no finite-sample
  guarantee.
- **The old C-TTA update was a bug:** `q += gamma (alpha - err)` shrank sets on
  misses. It is fixed (it is now ACI-style quantile tracking, a published method)
  and has a regression test. Its earlier "coverage restored" numbers are withdrawn.
- **Full-model INT8** (FX static post-training quantization): size 95.2 -> 24.3 MB,
  single-thread CPU latency 109 -> 26.6 ms, top-1 86.60 -> 84.66% (protocol A
  campaign, EVIDENCE.md 8.5). Conformal coverage under INT8 has been measured
  before by others; ours is a measurement on this model, not a first.

## 2. Headline (EVIDENCE.md section 8, 3 seeds, 75 corruption conditions)

On identical ETA-adapted logits, RTC+ETA reaches mean coverage 0.931 at mean set
size 12.99, and EACP2 reaches 0.975 at 21.79. **Because the coverages differ, the
set sizes are not compared like for like.** The matched-coverage comparison
(each method moved to the same coverage, and EACP with its exponent tuned on the
same training shifts as RTC) is in EVIDENCE.md section 9. Until then no
"smaller sets than EACP" claim is made.

---

## 1b. Superseded material (kept for the record)

The sections below are from the first measurement campaign (2026-11-14). The
synthetic-stream C-TTA table that stood here earlier reported recovery that only
happened because the buggy update saturated at its ceiling. It is withdrawn.

### 2.3 Measured on real Food-101 (2026-11-14 campaign)

Harness `src/measure_food101_conformal.py`, artifact
`results/food101_measured.json`, frozen ImageNet ResNet-50 backbone with a
fine-tuned linear head (top-1 71.32%), alpha = 0.10, 5,050 calibration /
20,200 evaluation samples, seed 42, NVIDIA L4:

| Regime | Static split-conformal | Online C-TTA (as implemented) |
| :--- | :---: | :---: |
| **Clean eval split** | **90.29%** (target 90%), set size 2.77 | - |
| **Gaussian noise, severity 3** | 18.79% (collapsed) | 7.87% severe-third (no recovery) |
| **Drift stream overall (noise s1-s3)** | 45.49% | 27.60% |

Measured corruption-collapse curve (static threshold): Gaussian noise
73.18/44.50/18.79%, defocus blur 87.61/80.79/58.27%, brightness
88.72/79.54/39.77% at severities 1/2/3. The static collapse is confirmed on
real data. The C-TTA recovery claim is NOT reproduced: the implemented
update drives q_t down on misses, shrinking prediction sets exactly when
they must grow (EVIDENCE.md section 7.3).

**Coverage survives INT8 quantization (new positive result):** recalibrated
on INT8 head probabilities, realized coverage is 90.37% against the 90%
target; transferring the FP32 threshold onto INT8 probabilities without
recalibration holds 90.23%. Head size -74.71%, top-1 -0.08 pp. This is a
measurement on our model, not a first: conformal coverage under INT8
quantization has been measured before (for example compressed-LLM
benchmarks, arXiv 2606.01850), and the 0.06-0.08 pp shift is inside
split-to-split noise.

---

## 3. Software Architecture & Directory Map

```text
Edge-Food-Vision-ResNet50/
├── README.md                                         # Master research documentation
├── requirements.txt                                  # Python dependencies
├── docs/
│   ├── CONFORMAL_RISK_AND_MARTINGALE_PROOFS.md       # Draft notes (split-CP validity, ACI-style bounds); not evidence
│   ├── IMPLEMENTATION_VERSIONS.md                    # Architecture guide for V1, V2, and V3
│   ├── fig_pruning_quantization_benchmark.png        # PAQ compression Pareto frontier
│   ├── fig_conformal_tta_dynamic_exit.png            # Withdrawn figure (buggy C-TTA, synthetic stream)
│   └── paper/
│       ├── RESEARCH_PAPER.md                         # Full IEEE TNNLS format research draft
│       └── Edge_Vision_Conformal_Risk_TNNLS.tex      # LaTeX manuscript source
├── implementations/                                  # Three concrete implementation versions
│   ├── v1_edge_device_runtime/                       # ONNX Runtime zero-copy execution engine
│   │   ├── onnx_runtime_engine.py
│   │   └── embedded_camera_inference_runner.py
│   ├── v2_conformal_risk_calibration/                # Split-conformal calibration & PAQ INT8
│   │   ├── conformal_prediction_engine.py
│   │   └── pruning_aware_quantization.py
│   └── v3_dynamic_exit_test_time_adaptation/         # Early-exit model; online tracker (sign-fixed quantile tracking)
│       ├── dynamic_early_exit_resnet50.py
│       └── online_conformal_tta_tracker.py
└── src/
    ├── conformal_prediction_and_pruning.py           # Conformal quantile calibration
    ├── conformal_tta_dynamic_exit.py                 # Stream adaptation runner
    ├── explainability.py                             # Grad-CAM attention heatmap generation
    ├── quantization.py                               # Symmetric per-channel INT8 routines
    └── uncertainty_ood.py                            # MC-Dropout epistemic uncertainty estimation
```

---

## 4. Execution & Reproduction Guide

```bash
# 1. Run Tier 1 Embedded Camera Streaming Loop:
python -m implementations.v1_edge_device_runtime.embedded_camera_inference_runner

# 2. Run Tier 2 Conformal Risk & PAQ Quantization Benchmark:
python -m implementations.v2_conformal_risk_calibration.pruning_aware_quantization

# 3. Run Tier 3 Dynamic Early Exit & Online C-TTA Stream Tracker:
python -m implementations.v3_dynamic_exit_test_time_adaptation.online_conformal_tta_tracker
```

---

## 5. Citation

```bibtex
@misc{koduru2026conformal,
  author = {Koduru, Yagnesh Kumar},
  title  = {Online Conformal Test-Time Adaptation and Dynamic Early-Exit Networks for Safe Edge Deep Learning},
  year   = {2026},
  note   = {Research manuscript draft; not peer reviewed},
  url    = {https://github.com/yagneshkumarkoduru/Edge-Food-Vision-ResNet50}
}
```
