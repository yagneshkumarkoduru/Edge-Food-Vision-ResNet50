#!/bin/bash
set -euo pipefail
export SEED=1 PILOT=0 EPOCHS=${EPOCHS:-10}
bash cloud/food_cp_pipeline.sh
