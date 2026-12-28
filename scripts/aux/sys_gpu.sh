#!/usr/bin/env bash
# A77: world model + alpha-beta dump for systems LO..HI-1. Usage: LO=0 HI=80 NG=4 PAR=8 sys_gpu.sh
cd ~/cfrisk; i=0; mkdir -p logs/sys1
for n in $(seq $LO $((HI-1))); do id=$(printf "sys%04d" $n)
  [ -f ~/cfrisk_data/sys1/ab/$id.npz ] && continue
  while [ ! -f ~/cfrisk_data/sys1/data/$id.npz ]; do sleep 15; done; sleep 10
  while [ $(jobs -rp | wc -l) -ge ${PAR:-8} ]; do sleep 3; done
  CUDA_VISIBLE_DEVICES=$((i % ${NG:-4})) OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab.py --sys $id > logs/sys1/$id.log 2>&1 & i=$((i+1))
done; wait; echo SYS GPU DONE $(date +%T)
