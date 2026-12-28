#!/usr/bin/env bash
# A83: collect ManiSkill systems LO..HI-1 (NP parallel) on rn04 (PPO checkpoints are node-local there).
cd ~/cfrisk; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; mkdir -p logs/sysms
for i in $(seq ${LO:-0} $((${HI:-63}-1))); do id=$(printf "ms%03d" $i)
  [ -f ~/cfrisk_data/sysms/data/$id.npz ] && continue
  while [ $(jobs -rp | wc -l) -ge ${NP:-28} ]; do sleep 2; done
  ~/envs/cfrisk-sim/bin/python data/collect_sysms.py --sys $id > logs/sysms/$id.log 2>&1 &
done; wait; echo SYSMS COLLECT DONE $(date +%T)
