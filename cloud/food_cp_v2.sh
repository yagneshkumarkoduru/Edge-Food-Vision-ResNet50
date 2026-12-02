#!/bin/bash
# Second campaign for one seed on one GPU instance:
#   R50 (cached checkpoint, logits and ETA streams from the first campaign): protocol B
#     (clean test calibration pool disjoint from every evaluation stream), tuned INT8.
#   ViT-B/16: fine-tune, logits, ETA, protocol B bench, dynamic INT8.
# Env: SEED, PILOT (1 = tiny pipeline test), RUN_OUT.
set -euo pipefail
SEED=${SEED:-0}
PILOT=${PILOT:-0}
VIT_EPOCHS=${VIT_EPOCHS:-5}
BUCKET=esfa-shd-runs-969739653654
S3P=s3://$BUCKET/research/edge-food
WORK=/opt/run/food
mkdir -p "$WORK" "$RUN_OUT"
export FOOD101_ROOT=$WORK/food-101 FOOD101_CACHE=$WORK/cache RESULTS_ROOT=$RUN_OUT GPU_LOCK=/tmp/gpu.lock
export FOOD_PILOT=$PILOT PYTHONUNBUFFERED=1
T0=$(date +%s)
stage() { echo "=== [$(( $(date +%s) - T0 ))s] $*"; echo "$(( $(date +%s) - T0 )) $*" >> "$RUN_OUT/stage_times.txt"; }
TAG=$([ "$PILOT" = 1 ] && echo pilot || echo full)
STATE1=$S3P/state/full/seed$SEED
STATE2=$S3P/state/v2$TAG/seed$SEED
SYNCX=(--exclude "ft_seed*" --exclude "*_u8.npy" --exclude "*.done" --exclude "*.tgz" --exclude "*labels.npy" --exclude "*.tmp*")

stage "env"
python -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0))"
stage "data"
if [ ! -f "$WORK/food-101/meta/classes.txt" ]; then
  aws s3 cp "$S3P/data/food-101.tar.gz" "$WORK/food-101.tar.gz" --only-show-errors
  [ "$(stat -c %s "$WORK/food-101.tar.gz")" = 4996278331 ] || { echo "unexpected archive size"; exit 3; }
  tar xzf "$WORK/food-101.tar.gz" -C "$WORK" && rm -f "$WORK/food-101.tar.gz"
fi
stage "decode"
python -m src.food101c.decode val test train_full
mkdir -p "$FOOD101_CACHE"
if [ "$PILOT" = 1 ]; then   # pilot streams are shorter; full-length ETA test logits would not match
  aws s3 sync "$STATE1" "$FOOD101_CACHE" --only-show-errors --exclude "rtc_*" --exclude "eta_ft_seed*/test_*" || true
else
  aws s3 sync "$STATE1" "$FOOD101_CACHE" --only-show-errors --exclude "rtc_*" || true
fi
aws s3 sync "$STATE2" "$FOOD101_CACHE" --only-show-errors || true
( while true; do sleep 300; aws s3 sync "$FOOD101_CACHE" "$STATE2" --only-show-errors "${SYNCX[@]}" \
    --exclude "logits_ft_seed*/test_*" --exclude "eta_ft_seed*/test_*" --exclude "logits_ft_seed*/val_*" \
    --exclude "eta_ft_seed*/val_*" || true; done ) &
SYNC_PID=$!

R=ft_seed$SEED
stage "r50 pool logits"
python -m src.food101c.make_logits --ckpt "$R" --seeds "$SEED" --splits testcal
stage "r50 pool eta"
python -m src.food101c.eta_streams --ckpt "$R" --split testcal --seeds "$SEED"
for PR in testpool testpool_ruleA val_v2; do
  stage "r50 bench $PR"
  python -m src.food101c.bench --mode tune --ckpt "$R" --seed "$SEED" --protocol $PR
  python -m src.food101c.bench --mode test --ckpt "$R" --seed "$SEED" --protocol $PR
done
stage "r50 int8 v2"
[ "$PILOT" = 1 ] && export INT8_NSHIFT=64
python -m src.food101c.int8_v2 --ckpt "$R" --seed "$SEED" --protocol testpool

V=ftvit_seed$SEED
export FOOD_TEST_NSHIFT=$([ "$PILOT" = 1 ] && echo 256 || echo 4096) FOOD_CAL_NSHIFT=2048
stage "vit finetune"
if [ ! -f "$FOOD101_CACHE/$V.pt" ]; then
  if [ "$PILOT" = 1 ]; then
    python -m src.food101c.finetune --arch vit_b_16 --seeds "$SEED" --lr 0.003 --wd 0 --clip 1 --no-nesterov --epochs 1 --max-steps 200
  else
    python -m src.food101c.finetune --arch vit_b_16 --seeds "$SEED" --lr 0.003 --wd 0 --clip 1 --no-nesterov --epochs "$VIT_EPOCHS"
    aws s3 cp "$FOOD101_CACHE/$V.pt" "$S3P/ckpt/$V.pt" --only-show-errors
  fi
fi
stage "vit logits"
python -m src.food101c.make_logits --ckpt "$V" --seeds "$SEED" --splits testcal test
stage "vit eta pool"
python -m src.food101c.eta_streams --ckpt "$V" --split testcal --seeds "$SEED"
stage "vit eta test"
python -m src.food101c.eta_streams --ckpt "$V" --split test --seeds "$SEED"
stage "vit bench"
python -m src.food101c.bench --mode tune --ckpt "$V" --seed "$SEED" --protocol testpool
python -m src.food101c.bench --mode test --ckpt "$V" --seed "$SEED" --protocol testpool
stage "vit int8"
python -m src.food101c.int8_v2 --ckpt "$V" --seed "$SEED" --protocol testpool
aws s3 sync "$FOOD101_CACHE" "$STATE2" --only-show-errors "${SYNCX[@]}" --exclude "logits_ft_seed*/test_*" \
  --exclude "eta_ft_seed*/test_*" --exclude "logits_ft_seed*/val_*" --exclude "eta_ft_seed*/val_*" || true
kill "$SYNC_PID" 2>/dev/null || true
stage "done"
python -c "import json,os;json.dump({'seed':$SEED,'pilot':$PILOT,'status':'ok','stage_times':open(os.environ['RUN_OUT']+'/stage_times.txt').read().split(chr(10))},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)"
