#!/bin/bash
set -euo pipefail
export FOOD_PILOT=1 SEEDS="0"
bash cloud/c100_pipeline.sh
