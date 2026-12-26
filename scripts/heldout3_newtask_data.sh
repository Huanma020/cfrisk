#!/usr/bin/env bash
# A36: data only (collection, queries) for the five new target tasks, seeds 40-44 (PROTOCOL_FINAL3 E). Resumable.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; SIM=~/envs/cfrisk-sim/bin/python; R=/var/tmp/cfrisk
SEEDS=${SEEDS:-"40 41 42 43 44"}; MSN="pickcube pushcube stackcube rollball"
tp() { case $1 in tool_hang) echo $R/data/$1/trans.npz;; *) echo $R/data/$1/seed$2/trans.npz;; esac; }
collect() { [ -f $R/data/tool_hang/trans.npz ] || OMP_NUM_THREADS=1 $SIM data/collect.py --task tool_hang --log results/h3_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200
  for s in $SEEDS; do for t in $MSN; do
  [ -f $(tp $t $s) ] || { echo "collect $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --seed $s --log results/h3_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; }
  done; done; echo COLLECT DONE $(date +%T); }
queries() { for s in $SEEDS; do for t in tool_hang $MSN; do
  q=$R/queries/$t/seed$s/q.npz; [ -f $q ] && continue
  while [ ! -f $(tp $t $s) ]; do sleep 30; done
  echo "queries $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/queries.py --task $t --seed $s --log results/h3_queries.jsonl 2>&1 | tail -1 | cut -c1-200
  done; done; echo QUERIES DONE $(date +%T); }
collect > logs/h3n_collect.log 2>&1 & queries > logs/h3n_queries.log 2>&1 & wait; echo H3N DATA DONE $(date +%T)
