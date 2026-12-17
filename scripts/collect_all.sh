#!/usr/bin/env bash
# Sequential data collection (each uses all 32 cores). Skips outputs that already exist (resumable).
cd "$(dirname "$0")/.."
PY=~/envs/cfrisk-sim/bin/python; export OMP_NUM_THREADS=1
run() { local out=$1; shift; if [ -f "$out" ]; then echo "skip $out"; else echo "start $* $(date +%T)"; $PY data/collect.py "$@" 2>&1 | grep -v "WARNING\|vulkan\|warn(" | tail -1 | cut -c1-300; fi; }
for t in ${RM_TASKS:-lift can square}; do run /var/tmp/cfrisk/data/$t/trans.npz --task $t; done
for s in ${SEEDS:-0 1 2}; do for t in ${MS_TASKS:-pullcube pokecube liftpeg}; do run /var/tmp/cfrisk/data/$t/seed$s/trans.npz --task $t --seed $s; done; done
echo ALL DONE $(date +%T)
