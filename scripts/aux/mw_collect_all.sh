#!/usr/bin/env bash
# A72: Meta-World data + queries for all 50 tasks, seeds 0-4, to home (rn00's /var/tmp is lost on Dec 28).
cd ~/cfrisk; export CFRISK_DATA=$HOME/cfrisk_data/mw/data CFRISK_QDIR=$HOME/cfrisk_data/mw/queries MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
T=$(~/envs/cfrisk-mw/bin/python -c "import json; d=json.load(open('data/mw_split.json')); print(' '.join(d['dev']+d['heldout']))")
for s in 0 1 2 3 4; do for t in $T; do
  [ -f $CFRISK_QDIR/$t/seed$s/q.npz ] && continue
  while [ $(jobs -rp | wc -l) -ge ${NP:-28} ]; do sleep 3; done
  ~/envs/cfrisk-mw/bin/python data/collect_mw.py --task $t --seed $s 2>&1 | grep '^{' | cut -c1-260 &
done; done; wait; echo MW COLLECT DONE $(date +%T)
