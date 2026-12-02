#!/bin/bash
set -euo pipefail
export SEED=2 PILOT=0 EPOCHS=${EPOCHS:-10}
bash cloud/food_cp_pipeline.sh
