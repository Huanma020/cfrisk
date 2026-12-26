#!/usr/bin/env bash
# A32: data only (collection, queries with twin outcomes) for the third held-out set, seeds 40-49.
# No world model, feature, score or metric is computed here. Resumable.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; SIM=~/envs/cfrisk-sim/bin/python; R=/var/tmp/cfrisk
SEEDS=${SEEDS:-"40 41 42 43 44 45 46 47 48 49"}
tp() { case $1 in lift|can|square) echo $R/data/$1/trans.npz;; *) echo $R/data/$1/seed$2/trans.npz;; esac; }
collect() { for s in $SEEDS; do for t in pullcube pokecube liftpeg; do
  [ -f $(tp $t $s) ] || { echo "collect $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --seed $s --log results/h3_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; }
  done; done; echo COLLECT DONE $(date +%T); }
queries() { for s in $SEEDS; do for t in lift can square pullcube pokecube liftpeg; do
  q=$R/queries/$t/seed$s/q.npz; [ -f $q ] && continue
  while [ ! -f $(tp $t $s) ]; do sleep 30; done
  echo "queries $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/queries.py --task $t --seed $s --log results/h3_queries.jsonl 2>&1 | tail -1 | cut -c1-200
  done; done; echo QUERIES DONE $(date +%T); }
collect > logs/h3_collect.log 2>&1 & queries > logs/h3_queries.log 2>&1 & wait; echo H3 DATA DONE $(date +%T)
