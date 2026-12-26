#!/usr/bin/env bash
# Rebuild node-local dev data on a new node (rn03's /var/tmp/cfrisk is gone; ASSUMPTIONS A30).
# Same code and settings as the original runs; result lines go to results/regen_*.jsonl so the originals stay untouched.
# Resumable: every stage skips outputs that exist. Usage: SEEDS="0 1 2 3 4" scripts/regen_pipeline.sh
cd "$(dirname "$0")/.."; SEEDS=${SEEDS:-"0 1 2 3 4"}; LS=$(echo $SEEDS | tr " " "_"); TASKS="lift can square pullcube pokecube liftpeg"
SIM=~/envs/cfrisk-sim/bin/python; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk
export CFRISK_PROXY_LOG=results/regen_proxy_dump.jsonl
tp() { case $1 in lift|can|square) echo $R/data/$1/trans.npz;; *) echo $R/data/$1/seed$2/trans.npz;; esac; }
collect() {
  for t in lift can square; do [ -f $R/data/$t/trans.npz ] || OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --log results/regen_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; done
  for s in $SEEDS; do for t in pullcube pokecube liftpeg; do
    [ -f $(tp $t $s) ] || { echo "collect $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --seed $s --log results/regen_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; }
  done; done; echo COLLECT DONE $(date +%T); }
queries() {
  for s in $SEEDS; do for t in $TASKS; do
    q=$R/queries/$t/seed$s/q.npz; [ -f $q ] && continue
    while [ ! -f $(tp $t $s) ]; do sleep 30; done
    echo "queries $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/queries.py --task $t --seed $s --log results/regen_queries.jsonl 2>&1 | tail -1 | cut -c1-200
  done; done; echo QUERIES DONE $(date +%T); }
gpu() { i=0
  for s in $SEEDS; do for t in $TASKS; do
    [ -f $R/dump_v3/${t}_s${s}_flip.npz ] && continue
    while [ ! -f $R/queries/$t/seed$s/q.npz ]; do sleep 30; done; sleep 5
    while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 10; done
    g=$((i % 4)); i=$((i+1)); echo "gpu $t s$s gpu$g $(date +%T)"
    ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2
      [ $(ls $R/dump_robot/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/regen_robot_eval.jsonl > logs/regen_eval_${t}_s$s.log 2>&1
      [ -f $R/dump_proxy/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s > logs/regen_proxy_${t}_s$s.log 2>&1
      $PY scripts/feat_v3.py --task $t --seed $s >> logs/regen_proxy_${t}_s$s.log 2>&1; echo "done $t s$s $(date +%T)" ) &
  done; done; wait; echo GPU DONE $(date +%T); }
collect > logs/regen_collect_$LS.log 2>&1 & queries > logs/regen_queries_$LS.log 2>&1 & gpu > logs/regen_gpu_$LS.log 2>&1 & wait; echo REGEN DONE $(date +%T)
