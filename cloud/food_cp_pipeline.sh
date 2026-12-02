#!/bin/bash
# Food-101-C conformal pipeline for one model seed on one GPU instance.
# Env: SEED (model seed = stream seed), PILOT (1 = tiny pipeline test), EPOCHS, RUN_OUT, RUN_DATA.
set -euo pipefail
SEED=${SEED:-0}
PILOT=${PILOT:-0}
EPOCHS=${EPOCHS:-10}
LR=${LR:-0.01}
BUCKET=esfa-shd-runs-969739653654
S3P=s3://$BUCKET/research/edge-food
WORK=/opt/run/food
mkdir -p "$WORK" "$RUN_OUT/logs"
export FOOD101_ROOT=$WORK/food-101 FOOD101_CACHE=$WORK/cache RESULTS_ROOT=$RUN_OUT GPU_LOCK=/tmp/gpu.lock
export FOOD_PILOT=$PILOT PYTHONUNBUFFERED=1
CK=ft_seed$SEED
T0=$(date +%s)
stage() { echo "=== [$(( $(date +%s) - T0 ))s] $*"; echo "$(( $(date +%s) - T0 )) $*" >> "$RUN_OUT/stage_times.txt"; }

stage "env"
python -c "import torch,torchvision,numpy,PIL;print(torch.__version__,torchvision.__version__,numpy.__version__,PIL.__version__,torch.cuda.get_device_name(0))"
nproc; free -g; df -h /opt | tail -1

stage "data"
if [ ! -f "$WORK/food-101/meta/classes.txt" ]; then
  if ! aws s3 cp "$S3P/data/food-101.tar.gz" "$WORK/food-101.tar.gz" --only-show-errors; then
    curl -fsSL --retry 5 -o "$WORK/food-101.tar.gz" https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz
    aws s3 cp "$WORK/food-101.tar.gz" "$S3P/data/food-101.tar.gz" --only-show-errors || echo "WARNING: archive cache upload failed"
  fi
  SZ=$(stat -c %s "$WORK/food-101.tar.gz"); echo "archive bytes $SZ"
  [ "$SZ" = 4996278331 ] || { echo "unexpected archive size $SZ"; exit 3; }
  tar xzf "$WORK/food-101.tar.gz" -C "$WORK" && rm -f "$WORK/food-101.tar.gz"
fi
stage "decode"
python -m src.food101c.decode val test train_full

# Resumable on spot: restore stage outputs (checkpoint, logits, ETA logits, fitted RTC) of an
# earlier interrupted run of this seed, and mirror them to S3 every 5 minutes.
STATE=$S3P/state/$([ "$PILOT" = 1 ] && echo pilot || echo full)/seed$SEED
aws s3 sync "$STATE" "$FOOD101_CACHE" --only-show-errors || true
( while true; do sleep 300; aws s3 sync "$FOOD101_CACHE" "$STATE" --only-show-errors     --exclude "*_u8.npy" --exclude "*.done" --exclude "*.tgz" --exclude "*labels.npy" --exclude "*.tmp*" || true; done ) &
SYNC_STATE_PID=$!

stage "finetune"
if [ ! -f "$FOOD101_CACHE/$CK.pt" ] && [ "$PILOT" = 0 ] && aws s3 cp "$S3P/ckpt/$CK.pt" "$FOOD101_CACHE/$CK.pt" --only-show-errors 2>/dev/null; then
  echo "reusing checkpoint $S3P/ckpt/$CK.pt"
fi
if [ ! -f "$FOOD101_CACHE/$CK.pt" ]; then
  if [ "$PILOT" = 1 ]; then
    python -m src.food101c.finetune --seeds "$SEED" --lr "$LR" --epochs 1 --max-steps 300
  else
    python -m src.food101c.finetune --seeds "$SEED" --lr "$LR" --epochs "$EPOCHS"
    aws s3 cp "$FOOD101_CACHE/$CK.pt" "$S3P/ckpt/$CK.pt" --only-show-errors
  fi
fi

stage "source logits"
python -m src.food101c.make_logits --ckpt "$CK" --seeds "$SEED" --splits val test
stage "eta val"
python -m src.food101c.eta_streams --ckpt "$CK" --split val --seeds "$SEED"
stage "eta test"
python -m src.food101c.eta_streams --ckpt "$CK" --split test --seeds "$SEED"
TAG=$([ "$PILOT" = 1 ] && echo pilot || echo full)
stage "cache upload"
tar czf "$WORK/cache_$CK.tgz" -C "$FOOD101_CACHE" "logits_$CK" "eta_$CK" val_labels.npy test_labels.npy
aws s3 cp "$WORK/cache_$CK.tgz" "$S3P/cache/$TAG/cache_$CK.tgz" --only-show-errors || echo "WARNING: cache upload failed"
stage "bench tune"
python -m src.food101c.bench --mode tune --ckpt "$CK" --seed "$SEED"
stage "bench test"
python -m src.food101c.bench --mode test --ckpt "$CK" --seed "$SEED"
stage "int8"
[ "$PILOT" = 1 ] && export INT8_NSHIFT=128
python -m src.food101c.int8 --ckpt "$CK" --seed "$SEED"
aws s3 sync "$FOOD101_CACHE" "$STATE" --only-show-errors --exclude "*_u8.npy" --exclude "*.done" --exclude "*.tgz" --exclude "*labels.npy" --exclude "*.tmp*" || true
kill "$SYNC_STATE_PID" 2>/dev/null || true
stage "done"
python - <<PY
import json, os
json.dump({"seed": $SEED, "pilot": $PILOT, "epochs": $EPOCHS, "lr": $LR, "status": "ok",
           "stage_times": open(os.environ["RUN_OUT"] + "/stage_times.txt").read().split("\n")},
          open(os.environ["RUN_OUT"] + "/summary.json", "w"), indent=1)
PY
