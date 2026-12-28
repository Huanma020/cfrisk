#!/usr/bin/env bash
# A62: dump_dec2 for the new tasks (dev seeds 0-9) on rn05 -> /var/tmp/cfrisk/dump_dec2n, then copy to home.
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
ls /var/tmp/cfrisk/dump_v3 | grep -cE 'placesphere|pullcubetool'
for s in 0 1 2 3 4 5 6 7 8 9; do for t in placesphere pullcubetool; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 2; done
  CFRISK_DUMP_DEC2=/var/tmp/cfrisk/dump_dec2n CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/dec_dump2.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; wait; echo DEC2N DONE $(date +%T); ls /var/tmp/cfrisk/dump_dec2n | wc -l
mkdir -p ~/cfrisk_data/dump_dec2n && cp /var/tmp/cfrisk/dump_dec2n/*.npz ~/cfrisk_data/dump_dec2n/ && du -sh ~/cfrisk_data/dump_dec2n
