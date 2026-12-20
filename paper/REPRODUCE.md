# Reproducing the preprint

Branch `research/food-cp` of `Edge-Food-Vision-ResNet50`. Every table and figure in
`paper/main.tex` is generated from committed result files by one script, and those
files can be regenerated on a CPU from the stored logits, or from the raw Food-101
archive with a GPU.

## 1. Tables and figures from committed results (CPU, seconds)

```bash
python -m src.food101c.paper_tables       # numpy + matplotlib
```

Reads `results/food101c/v2_rescore/` and writes `paper/tables/*.tex|*.md`,
`paper/tables/numbers.json` (every number quoted in the text) and
`paper/figures/frontier_*.pdf|png`.

| Paper item | Generated file | Input files (per seed s = 0, 1, 2) |
|---|---|---|
| Table 1 (ResNet-50 + ETA) | `tables/main_eta_r50.tex` | `bench_test_ft_seed{s}_seed{s}_testpool.json`, `meta_margin_ft_seed{s}_seed{s}_testpool.json`, `curves_ft_seed{s}_seed{s}_testpool.json` |
| Table 2 (ResNet-50, source) | `tables/main_src_r50.tex` | same |
| Table 3 (ViT-B/16 + ETA) | `tables/main_eta_vit.tex` | the `ftvit` versions of the same files |
| Table 4 (matching rules) | `tables/matching_r50.tex` | `curves_ft_*` |
| Table 5 (margin ablation) | `tables/ablation_r50.tex` | `meta_margin_ft_*` |
| Table 7 (per family) | `tables/family.tex` | `bench_test_*`, `meta_margin_*` |
| Figure 1 | `figures/frontier_r50.pdf` | `curves_ft_*.npz`, `bench_test_ft_*`, `meta_margin_ft_*` |
| Tables in Appendix (ViT ablation, source ViT) | `tables/ablation_vit.tex`, `tables/main_src_vit.tex` | `ftvit` files |

## 2. Result files from stored logits (CPU, about 1.5 hours for both models)

The logits and ETA-adapted logits of every stream are mirrored in the project S3
bucket under `research/edge-food/state/` (about 5 GB for what is needed):

- ResNet-50 test streams: `state/full/seed{s}/logits_ft_seed{s}/test_*`, `state/full/seed{s}/eta_ft_seed{s}/test_*`
- ResNet-50 pool streams: `state/v2full/seed{s}/logits_ft_seed{s}/testcal_*`, `state/v2full/seed{s}/eta_ft_seed{s}/testcal_*`
- ViT-B/16: `state/v2full/seed{s}/logits_ftvit_seed{s}/*`, `state/v2full/seed{s}/eta_ftvit_seed{s}/*`

With those in `$CACHE` (labels are rebuilt from the split layout; the script checks
them against the stored clean top-1):

```bash
export FOOD101_CACHE=$CACHE RESULTS_ROOT=$OUT
for s in 0 1 2; do
  python -m src.food101c.rescore_cpu --ckpt ft_seed$s --seed $s --protocol testpool   # tune + test, all baselines
  python -m src.food101c.meta_margin --ckpt ft_seed$s --seed $s --protocol testpool   # RTC-FC and its ablation
  python -m src.food101c.curves_cpu  --ckpt ft_seed$s --seed $s --protocol testpool   # per-condition curves, matched sizes
done
export FOOD_TEST_NSHIFT=4096 FOOD_CAL_NSHIFT=2048      # ViT streams are shorter
for s in 0 1 2; do
  python -m src.food101c.rescore_cpu --ckpt ftvit_seed$s --seed $s --protocol testpool
  python -m src.food101c.meta_margin --ckpt ftvit_seed$s --seed $s --protocol testpool
  python -m src.food101c.curves_cpu  --ckpt ftvit_seed$s --seed $s --protocol testpool
done
```

The CPU re-score reproduces the cloud runs' own tuning exactly (same window, level and
coefficients to 1e-8 for seed 0) and adds the baselines written after the cloud runs
(SAC-CP, EACP with tuned k, RTC without near families, matched curves). The cloud
runs' original outputs are kept in `results/food101c/v2/`.

## 3. Everything from the raw images (GPU)

Food-101 archive: `food-101.tar.gz` (4,996,278,331 bytes) from
data.vision.ee.ethz.ch (Bossard et al., ECCV 2014). Pipelines (one T4 GPU per seed):

- `cloud/food_cp_pipeline.sh`: decode, ResNet-50 fine-tune, Food-101-C logits, ETA streams (about 3 h per seed).
- `cloud/food_cp_v2.sh`: protocol-B pool logits and ETA streams, ViT-B/16 fine-tune, logits and ETA (about 6 h per seed).

Runs used for the paper (ledger records in `results/ledger/`): ResNet-50
20261202-063230 (seed 0), 20261202-063918 (seed 1), 20261202-064603 (seed 2);
second campaign 20261202-115219, -115242, -115303 (seeds 0, 1, 2; commit 18d2c3e).
The ViT INT8 stage at the end of the second campaign failed (TorchScript trace
check) and is not used.
