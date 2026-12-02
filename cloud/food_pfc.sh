#!/bin/bash
# Proxy-feedback conformal stage for one seed (Food-101-C, ResNet-50, protocol B).
# Needs the first-campaign state (checkpoint, test logits) and the v2 state (pool logits).
set -euo pipefail
SEED=${SEED:-0}
PILOT=${PILOT:-0}
BUCKET=esfa-shd-runs-969739653654
S3P=s3://$BUCKET/research/edge-food
WORK=/opt/run/food
mkdir -p "$WORK" "$RUN_OUT"
export FOOD101_ROOT=$WORK/food-101 FOOD101_CACHE=$WORK/cache RESULTS_ROOT=$RUN_OUT GPU_LOCK=/tmp/gpu.lock
export FOOD_PILOT=$PILOT PYTHONUNBUFFERED=1
T0=$(date +%s)
stage() { echo "=== [$(( $(date +%s) - T0 ))s] $*"; echo "$(( $(date +%s) - T0 )) $*" >> "$RUN_OUT/stage_times.txt"; }
TAG=$([ "$PILOT" = 1 ] && echo pilot || echo full)
STATE3=$S3P/state/pfc$TAG/seed$SEED
SYNCX=(--exclude "ft_seed*" --exclude "*_u8.npy" --exclude "*.done" --exclude "*.tgz" --exclude "*labels.npy"
       --exclude "*.tmp*" --exclude "logits_*" --exclude "eta_ft_seed?/*")
stage "env"
python -c "import torch;print(torch.__version__,torch.cuda.get_device_name(0))"
stage "data"
if [ ! -f "$WORK/food-101/meta/classes.txt" ]; then
  aws s3 cp "$S3P/data/food-101.tar.gz" "$WORK/food-101.tar.gz" --only-show-errors
  [ "$(stat -c %s "$WORK/food-101.tar.gz")" = 4996278331 ] || { echo "unexpected archive size"; exit 3; }
  tar xzf "$WORK/food-101.tar.gz" -C "$WORK" && rm -f "$WORK/food-101.tar.gz"
fi
stage "decode"
python -m src.food101c.decode val test train_full
mkdir -p "$FOOD101_CACHE"
aws s3 cp "$S3P/ckpt/ft_seed$SEED.pt" "$FOOD101_CACHE/ft_seed$SEED.pt" --only-show-errors
aws s3 sync "$S3P/state/full/seed$SEED/logits_ft_seed$SEED" "$FOOD101_CACHE/logits_ft_seed$SEED" --only-show-errors --exclude "val_*"
aws s3 sync "$S3P/state/v2full/seed$SEED/logits_ft_seed$SEED" "$FOOD101_CACHE/logits_ft_seed$SEED" --only-show-errors
aws s3 sync "$STATE3" "$FOOD101_CACHE" --only-show-errors || true
ls "$FOOD101_CACHE/logits_ft_seed$SEED" | grep -c testcal_ | xargs echo "pool logit files:"
( while true; do sleep 300; aws s3 sync "$FOOD101_CACHE" "$STATE3" --only-show-errors "${SYNCX[@]}" || true; done ) &
SYNC_PID=$!
R=ft_seed$SEED
stage "rotation head"
[ -f "$FOOD101_CACHE/rothead_$R.pt" ] || python -m src.food101c.proxy train --ckpt "$R"
stage "proxy streams (source model)"
python -m src.food101c.proxy streams --ckpt "$R" --seeds "$SEED" --splits testcal test
stage "eta + proxy pool"
python -m src.food101c.eta_streams --ckpt "$R" --split testcal --seeds "$SEED" --proxy
stage "eta + proxy test"
python -m src.food101c.eta_streams --ckpt "$R" --split test --seeds "$SEED" --proxy
stage "bench pfc"
python -m src.food101c.bench_pfc --mode tune --ckpt "$R" --seed "$SEED"
python -m src.food101c.bench_pfc --mode test --ckpt "$R" --seed "$SEED"
aws s3 sync "$FOOD101_CACHE" "$STATE3" --only-show-errors "${SYNCX[@]}" || true
kill "$SYNC_PID" 2>/dev/null || true
stage "done"
python -c "import json,os;json.dump({'seed':$SEED,'pilot':$PILOT,'status':'ok','stage_times':open(os.environ['RUN_OUT']+'/stage_times.txt').read().split(chr(10))},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)"
