#!/usr/bin/env bash
# Usage: TASKS="..." SEEDS="..." [MW=1] NG=4 sys_old.sh
cd ~/cfrisk; i=0; mkdir -p logs/sys1x
[ -n "$MW" ] && export CFRISK_DATA=$HOME/cfrisk_data/mw/data CFRISK_QDIR=$HOME/cfrisk_data/mw/queries
for s in $SEEDS; do for t in $TASKS; do
  [ -f /var/tmp/cfrisk/wm/${t}_s$s.pt ] || { echo "no wm $t s$s"; continue; }
  while [ $(jobs -rp | wc -l) -ge ${PAR:-4} ]; do sleep 3; done
  CUDA_VISIBLE_DEVICES=$((i % ${NG:-4})) OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab_old.py --task $t --seed $s > logs/sys1x/${t}_s$s.log 2>&1 & i=$((i+1))
done; done; wait; echo SYS OLD DONE $(date +%T)
