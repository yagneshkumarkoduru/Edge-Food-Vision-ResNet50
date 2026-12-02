#!/bin/bash
set -euo pipefail
export SEED=0 PILOT=1
bash cloud/food_cp_pipeline.sh
