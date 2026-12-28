#!/usr/bin/env bash
# Stage 0: state-level dumps. Usage: TASKS="..." SEEDS="..." [MW=1] ab_run.sh
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
[ -n "$MW" ] && export CFRISK_DATA=$HOME/cfrisk_data/mw/data CFRISK_QDIR=$HOME/cfrisk_data/mw/queries
for s in $SEEDS; do for t in $TASKS; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/ab_dump.py --task $t --seed $s 2>&1 | tail -n 1 & i=$((i+1))
done; done; wait; echo AB DONE $(date +%T)
