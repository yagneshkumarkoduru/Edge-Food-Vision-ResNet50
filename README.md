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

- **Preprint:** [`paper/main.pdf`](paper/main.pdf) (source `paper/main.tex`, markdown
  rendering [`paper/PAPER.md`](paper/PAPER.md), reproduction guide
  [`paper/REPRODUCE.md`](paper/REPRODUCE.md)): *Label-Free Conformal Prediction under
  Image Corruption with a Shift-Family Conformal Margin*.
- **RTC-FC (ours, incremental):** a least-squares threshold regressor on six unlabeled
  window statistics (the regression principle is prior art: Yilmaz and Heckel 2022) plus
  a margin equal to the conformal quantile of leave-one-shift-family-out offsets. If a new
  corruption family is exchangeable with the 12 training families, every severity of it
  reaches the target coverage with probability >= 1 - delta. The group-level conformal
  argument is published (Dunn, Wasserman and Ramdas 2023); its use for label-free
  thresholds under shift is the contribution.
- **Food-101-C benchmark** (`src/food101c/`): the 15 ImageNet-C corruptions x 5
  severities re-implemented on Food-101, 3 seeds, calibration on a clean test pool that no
  evaluation image is drawn from (protocol B), training shifts disjoint from the test
  corruptions. **CIFAR-100-C** (official files, in-house ResNet-18, FP32 and INT8) is the
  second dataset (`src/cifar100c/`).
- **Published methods, implemented as baselines (not ours):** split CP, ETA, ECP / EACP
  (paper k and k tuned under the same budget), weighted CP, QTC, CHR- and DCR (Yilmaz and
  Heckel), SAC adapted to conformal (Salvador et al.), ACI and DtACI (with labels).
- **Withdrawn:** the earlier RTC headline ("40% smaller sets than EACP2") compared methods
  at unequal coverage and does not hold under protocol B (EVIDENCE.md 9.3); the old C-TTA
  update was a sign bug (fixed; it is published quantile tracking).

## 2. Headline: no silent misses (EVIDENCE.md section 10, 7 settings x 3 seeds)

Over 21 runs (Food-101-C with ResNet-50 and ViT-B/16, CIFAR-100-C with ResNet-18; with and
without ETA; FP32 and INT8), counting runs in which every one of the 75 corruption conditions
reaches 0.90 coverage:

| Rule | Every condition covered | Vacuous (all classes) | Some condition missed |
|---|---|---|---|
| **RTC-FC (ours)** | 14 | 6 | 1 |
| EACP / ECP, k tuned | 9 | 0 | 12 |
| QTC | 8 | 0 | 13 |
| EACP k=2, DCR, CHR-, SAC-CP, regressor without margin | 0 | 0 | 21 |

- RTC-FC's 6 vacuous runs are the CIFAR source model (FP32 and INT8), where one training family
  makes the margin infinite; this is visible at calibration time, and no label-free rule covers
  every condition on that model.
- Price: mean coverage 0.95 to 0.97 and sets about twice the per-condition oracle. Where another
  rule also covers every condition, RTC-FC's sets are 10 to 17% smaller on Food-101-C and 12 to
  34% larger on CIFAR-100-C.
- Cost: about 7 us and 88 KiB per stream on one CPU core, no backward pass; ETA costs 3x the
  forward time and 3 to 7x its memory and cannot run on an INT8 model.

| Model | Method | Mean cov. | Mean set | Worst condition | Conditions >= 0.90 |
|---|---|---|---|---|---|
| Food ResNet-50 + ETA | **RTC-FC** | 0.954 +/- 0.003 | 19.72 +/- 0.40 | 0.929 +/- 0.004 | 100% in every seed |
| Food ResNet-50 + ETA | EACP, k tuned | 0.977 +/- 0.002 | 23.08 +/- 1.40 | 0.952 +/- 0.009 | 100% |
| Food ViT-B/16 + ETA | **RTC-FC** | 0.958 +/- 0.002 | 26.82 +/- 0.57 | 0.926 +/- 0.004 | 100% in every seed |
| Food ViT-B/16 + ETA | QTC | 0.946 +/- 0.000 | 31.72 +/- 0.50 | 0.903 +/- 0.005 | 100 +/- 1% |
| CIFAR ResNet-18 + ETA | **RTC-FC** | 0.966 +/- 0.001 | 19.01 +/- 0.74 | 0.956 +/- 0.000 | 100% in every seed |
| CIFAR ResNet-18 + ETA | EACP, k tuned | 0.954 +/- 0.002 | 14.19 +/- 0.12 | 0.935 +/- 0.001 | 100% |

The guarantee rests on an exchangeability assumption across shift families that cannot be
checked without labels.

**INT8 deployment:** Food ResNet-50 95.2 -> 24.7 MB and 111.6 -> 30.3 ms single-thread (top-1
-0.45 pp); CIFAR ResNet-18 45.0 -> 11.4 MB and 19.3 -> 5.5 ms (top-1 -0.14 pp); every rule's
coverage behaviour is unchanged by INT8 (EVIDENCE.md 9.5 and 10.4).

**Compute:** about 14.6 USD of cloud GPU time on 2026-12-02 plus about 1.2 USD for CIFAR-100-C on 2026-12-21 (ledger in
`results/ledger/`, table in EVIDENCE.md 9.6); everything in the paper re-runs on a CPU
from stored logits.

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

**Coverage under INT8 quantization (a measurement on this model, not a first):** recalibrated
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
  title  = {Label-Free Conformal Prediction under Image Corruption with a Shift-Family Conformal Margin},
  year   = {2026},
  note   = {Preprint; not peer reviewed},
  url    = {https://github.com/yagneshkumarkoduru/Edge-Food-Vision-ResNet50}
}
```
