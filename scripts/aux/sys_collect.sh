#!/usr/bin/env bash
# A77: collect systems LO..HI-1 (NP parallel). Usage: LO=0 HI=120 NP=30 sys_collect.sh
cd ~/cfrisk; export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in $(seq $LO $((HI-1))); do id=$(printf "sys%04d" $i)
  [ -f ~/cfrisk_data/sys1/data/$id.npz ] && continue
  while [ $(jobs -rp | wc -l) -ge ${NP:-30} ]; do sleep 2; done
  ~/envs/cfrisk-mw/bin/python data/collect_sys.py --sys $id 2>&1 | grep '^{' | cut -c1-330 &
done; wait; echo SYS COLLECT DONE $(date +%T)
