#!/usr/bin/env bash
# A35: dev data with exogenous actuation noise (CFRISK_ACT_NOISE, shared by factual and twin outcomes), seeds 0-4.
# Separate data/query/dump dirs (suffix _an); result lines results/an_*.jsonl. Resumable.
cd "$(dirname "$0")/.."; SEEDS=${SEEDS:-"0 1 2 3 4"}; TASKS="lift can square pullcube pokecube liftpeg"
SIM=~/envs/cfrisk-sim/bin/python; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk
export CFRISK_ACT_NOISE=${CFRISK_ACT_NOISE:-0.2} CFRISK_DATA=$R/data_an CFRISK_QDIR=$R/queries_an CFRISK_PROXY_LOG=results/an_proxy_dump.jsonl
export CFRISK_DUMP=$R/dump_an CFRISK_PROXY_DUMP=$R/dump_proxy_an CFRISK_DUMP_V3=$R/dump_v3_an
tp() { case $1 in lift|can|square) echo $CFRISK_DATA/$1/trans.npz;; *) echo $CFRISK_DATA/$1/seed$2/trans.npz;; esac; }
collect() {
  for t in lift can square; do [ -f $(tp $t 0) ] || OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --log results/an_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; done
  for s in $SEEDS; do for t in pullcube pokecube liftpeg; do
    [ -f $(tp $t $s) ] || { echo "collect $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --seed $s --log results/an_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; }
  done; done; echo COLLECT DONE $(date +%T); }
queries() {
  for s in $SEEDS; do for t in $TASKS; do
    [ -f $CFRISK_QDIR/$t/seed$s/q.npz ] && continue
    while [ ! -f $(tp $t $s) ]; do sleep 30; done
    echo "queries $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/queries.py --task $t --seed $s --log results/an_queries.jsonl 2>&1 | tail -1 | cut -c1-200
  done; done; echo QUERIES DONE $(date +%T); }
gpu() { i=0
  for s in $SEEDS; do for t in $TASKS; do
    [ -f $CFRISK_DUMP_V3/${t}_s${s}_flip.npz ] && continue
    while [ ! -f $CFRISK_QDIR/$t/seed$s/q.npz ]; do sleep 30; done; sleep 5
    while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 10; done
    g=$((i % 4)); i=$((i+1)); echo "gpu $t s$s gpu$g $(date +%T)"
    ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2
      [ $(ls $CFRISK_DUMP/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/an_robot_eval.jsonl > logs/an_eval_${t}_s$s.log 2>&1
      [ -f $CFRISK_PROXY_DUMP/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s > logs/an_proxy_${t}_s$s.log 2>&1
      $PY scripts/feat_v3.py --task $t --seed $s >> logs/an_proxy_${t}_s$s.log 2>&1; echo "done $t s$s $(date +%T)" ) &
  done; done; wait; echo GPU DONE $(date +%T); }
collect > logs/an_collect.log 2>&1 & queries > logs/an_queries.log 2>&1 & gpu > logs/an_gpu.log 2>&1 & wait; echo AN DONE $(date +%T)
