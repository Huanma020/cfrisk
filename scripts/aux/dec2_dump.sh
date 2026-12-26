#!/usr/bin/env bash
# A50: dump_dec2 for dev seeds 0-9, six tasks, 4 GPUs.
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
for s in 0 1 2 3 4 5 6 7 8 9; do for t in can lift liftpeg pokecube pullcube square; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/dec_dump2.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; wait; echo DEC2 DUMP DONE $(date +%T); ls /var/tmp/cfrisk/dump_dec2 | wc -l
