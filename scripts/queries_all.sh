#!/usr/bin/env bash
# Query sets for all tasks x dev seeds 0-2 (seed 0 first). Waits for each trans.npz; skips existing q.npz.
cd "$(dirname "$0")/.."; PY=~/envs/cfrisk-sim/bin/python; export OMP_NUM_THREADS=1
tp() { case $1 in lift|can|square|tool_hang) echo /var/tmp/cfrisk/data/$1/trans.npz;; *) echo /var/tmp/cfrisk/data/$1/seed$2/trans.npz;; esac; }
for s in ${SEEDS:-0 1 2}; do for t in ${ALL_TASKS:-lift can square pullcube pokecube liftpeg}; do
  q=/var/tmp/cfrisk/queries/$t/seed$s/q.npz; [ -f $q ] && { echo "skip $t s$s"; continue; }
  while [ ! -f $(tp $t $s) ]; do sleep 30; done
  echo "start $t s$s $(date +%T)"; $PY data/queries.py --task $t --seed $s 2>&1 | grep -v "WARNING\|vulkan\|warn(" | tail -1 | cut -c1-250
done; done; echo QUERIES DONE $(date +%T)
