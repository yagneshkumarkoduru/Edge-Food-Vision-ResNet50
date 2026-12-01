#!/bin/bash
# Full Food-101-C / conformal / INT8 campaign, in order. Run from the repository root.
# Data: official Food-101 archive extracted to $FOOD101_ROOT (default ../../data/food-101/food-101).
set -e
PY=${PY:-.venv/Scripts/python.exe}
STAGE=${1:-all}
run() { echo "=== $* ($(date))"; "$PY" -m "$@"; }

if [[ $STAGE == all || $STAGE == data ]]; then
  run src.food101c.decode val test train_full
fi
if [[ $STAGE == all || $STAGE == probe ]]; then
  run src.food101c.probe
  run src.food101c.remeasure_ctta
fi
if [[ $STAGE == all || $STAGE == finetune ]]; then
  [ -f results/food101c/goal2_finetune_pilot.json ] || run src.food101c.finetune --pilot --lrs 0.01 0.02 0.04 --epochs 2
  LR=$("$PY" -c "import json;print(json.load(open('results/food101c/goal2_finetune_pilot.json'))['chosen_lr'])")
  EP=${EPOCHS:-12}
  for s in 0 1 2; do
    [ -f results/food101c/goal2_finetune_seed$s.json ] || run src.food101c.finetune --seeds $s --lr $LR --epochs $EP
  done
fi
if [[ $STAGE == all || $STAGE == logits ]]; then
  run src.food101c.make_logits --ckpt ft_seed0 --splits val test
fi
if [[ $STAGE == all || $STAGE == eta ]]; then
  run src.food101c.eta_streams --ckpt ft_seed0 --split test --seeds 0 1 2
fi
if [[ $STAGE == all || $STAGE == bench ]]; then
  run src.food101c.bench --mode tune --seeds 0 1 2
  run src.food101c.bench --mode test --seeds 0 1 2
fi
if [[ $STAGE == all || $STAGE == int8 ]]; then
  run src.food101c.quant_int8 --ckpt ft_seed0
fi
echo "=== STAGE $STAGE DONE ($(date))"
