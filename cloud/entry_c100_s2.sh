#!/bin/bash
set -euo pipefail
export FOOD_PILOT=0 SEEDS="2"
bash cloud/c100_pipeline.sh
