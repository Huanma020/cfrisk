#!/usr/bin/env bash
# A83: world model + alpha-beta dump for ManiSkill systems (waits for each data file).
cd ~/cfrisk; i=0; export SYSFILE=data/systems_ms.json CFRISK_SYS_BASE=~/cfrisk_data/sysms
for n in $(seq ${LO:-0} $((${HI:-63}-1))); do id=$(printf "ms%03d" $n)
  [ -f ~/cfrisk_data/sysms/ab/$id.npz ] && continue
  while [ ! -f ~/cfrisk_data/sysms/data/$id.npz ]; do sleep 15; done; sleep 10
  while [ $(jobs -rp | wc -l) -ge ${PAR:-8} ]; do sleep 3; done
  CUDA_VISIBLE_DEVICES=$((i % ${NG:-4})) OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab.py --sys $id > logs/sysms/${id}_ab.log 2>&1 & i=$((i+1))
done; wait; echo SYSMS GPU DONE $(date +%T)
