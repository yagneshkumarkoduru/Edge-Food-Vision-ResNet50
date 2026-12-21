#!/bin/bash
# CIFAR-100-C second dataset: data from the official sources, then per seed the GPU stage
# (src/cifar100c/run.py) followed by the CPU benchmark (bench via rescore_cpu, family margin,
# per-condition curves) for the FP32+ETA model and the INT8 model, in the background.
# Env: SEEDS (default "0 1 2"), FOOD_PILOT (1 = tiny pipeline test), RUN_OUT, RUN_DATA.
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2"}
export CP_DATASET=cifar100 PYTHONUNBUFFERED=1
D=/opt/run/c100data; C=/opt/run/c100cache
mkdir -p "$D" "$C" "$RUN_OUT/results"
export FOOD101_CACHE=$C RESULTS_ROOT=$RUN_OUT
T0=$(date +%s)
stage() { echo "=== [$(( $(date +%s) - T0 ))s] $*"; echo "$(( $(date +%s) - T0 )) $*" >> "$RUN_OUT/stage_times.txt"; }
stage data
curl -sSL -o "$D/c100.tgz" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
echo "eb9058c3a382ffc7106e4002c42a8d85  $D/c100.tgz" | md5sum -c -
tar xzf "$D/c100.tgz" -C "$D" && rm "$D/c100.tgz"
# official archive (zenodo record 3555552); a verified copy is kept in the run bucket so reruns skip the slow download
MIRROR=s3://esfa-shd-runs-969739653654/research/edge-food/data/CIFAR-100-C.tar
if aws s3 cp "$MIRROR" "$D/c100c.tar" --only-show-errors 2>/dev/null && echo "11f0ed0f1191edbf9fa23466ae6021d3  $D/c100c.tar" | md5sum -c -; then
  echo "CIFAR-100-C from the verified mirror"
else
  curl -sSL -o "$D/c100c.tar" "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"
  echo "11f0ed0f1191edbf9fa23466ae6021d3  $D/c100c.tar" | md5sum -c -
  aws s3 cp "$D/c100c.tar" "$MIRROR" --only-show-errors || true
fi
tar xf "$D/c100c.tar" -C "$D" && rm "$D/c100c.tar"
ls "$D" "$D/CIFAR-100-C" | head -30
bench() {   # CPU benchmark for one seed, both models
  local s=$1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.rescore_cpu --ckpt c100_seed$s --seed $s --protocol testpool > "$RUN_OUT/bench_c100_$s.log" 2>&1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.meta_margin --ckpt c100_seed$s --seed $s --protocol testpool >> "$RUN_OUT/bench_c100_$s.log" 2>&1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.curves_cpu --ckpt c100_seed$s --seed $s --protocol testpool >> "$RUN_OUT/bench_c100_$s.log" 2>&1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.rescore_cpu --ckpt c100q_seed$s --seed $s --protocol testpool --no-eta > "$RUN_OUT/bench_c100q_$s.log" 2>&1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.meta_margin --ckpt c100q_seed$s --seed $s --protocol testpool >> "$RUN_OUT/bench_c100q_$s.log" 2>&1
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m src.food101c.curves_cpu --ckpt c100q_seed$s --seed $s --protocol testpool >> "$RUN_OUT/bench_c100q_$s.log" 2>&1
  echo "bench seed $s done" >> "$RUN_OUT/stage_times.txt"
}
PIDS=""
for s in $SEEDS; do
  stage "gpu seed $s"
  python -m src.cifar100c.run --seed "$s" --data "$D"
  # keep this seed's logits in the synced output at once (a spot interruption lost them in 20261221-004802)
  tar czf "$RUN_OUT/c100_logits_seed$s.tgz" -C "$C" logits_c100_seed$s logits_c100q_seed$s eta_c100_seed$s test_labels.npy val_labels.npy
  stage "bench seed $s (background)"
  nice -n 10 bash -c "$(declare -f bench); bench $s" & PIDS="$PIDS $!"
done
stage "waiting for benches"
for p in $PIDS; do wait "$p" || echo "bench pid $p failed"; done
# fitted RTC models (small) for a local re-score
tar czf "$RUN_OUT/c100_rtc_pickles.tgz" -C "$C" $(cd "$C" && ls rtc_*.pkl)
stage done
python -c "import json,os;json.dump({'status':'ok','stage_times':open(os.environ['RUN_OUT']+'/stage_times.txt').read().split(chr(10))},open(os.environ['RUN_OUT']+'/summary.json','w'),indent=1)"
