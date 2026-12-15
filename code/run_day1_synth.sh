#!/usr/bin/env bash
# Day-1 synthetic sweep for cf_risk (numpy only, CPU). Usage: bash run_day1_synth.sh [OUT] [SEEDS...]
# Dev seeds only (0-9). ~5-15 s per run on one core; runs 4 in parallel.
set -euo pipefail
PY=${PY:-$HOME/.conda/envs/qcpu/bin/python}   # cfrisk patch: qcpu numpy, not system python3
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${OMP_NUM_THREADS:-8}
S=$(cd "$(dirname "$0")" && pwd)/cfrisk_synth.py
OUT=${1:-results/day1_synth.jsonl}; shift || true
SEEDS=${@:-0 1 2}
mkdir -p "$(dirname "$OUT")"
jobs=()
for seed in $SEEDS; do
 for pol in uniform narrow; do
  for cfg in "--lam 0" "--lam 0.5" "--lam 1.0" "--wall 0.5 --h 0.3" "--rot 0.5"; do
   jobs+=("$PY -I $S $cfg --policy $pol --seed $seed --tag day1 --out $OUT")
  done; done; done
# p sweep (H: action dimension) on the gain fault and the wall, seed 0 only
for p in 1 4 8; do for cfg in "--lam 1.0" "--wall 0.5 --h 0.3"; do
  jobs+=("$PY -I $S $cfg --p $p --policy uniform --seed 0 --tag day1_p --out $OUT"); done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I{} bash -c '{} > /dev/null'
echo done: $(wc -l < "$OUT") lines in $OUT
