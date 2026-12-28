#!/usr/bin/env bash
# A71: episode outcomes for the given tasks/seeds, one unit at a time (32 procs). Usage: TASKS="..." SEEDS="..." epi_run.sh
cd ~/cfrisk
for s in $SEEDS; do for t in $TASKS; do
  [ -f /var/tmp/cfrisk/epi/${t}_s$s.npz ] && [ -z "$FORCE" ] && continue
  OMP_NUM_THREADS=1 ~/envs/cfrisk-sim/bin/python scripts/episode_outcome.py --task $t --seed $s --procs 32 2>&1 | tail -n 1 | cut -c1-300
done; done; echo EPI DONE $(date +%T); mkdir -p ~/cfrisk_data/epi && cp /var/tmp/cfrisk/epi/*.npz ~/cfrisk_data/epi/
