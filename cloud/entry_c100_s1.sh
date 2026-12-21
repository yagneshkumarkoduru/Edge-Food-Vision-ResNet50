#!/bin/bash
set -euo pipefail
export FOOD_PILOT=0 SEEDS="1"
bash cloud/c100_pipeline.sh
