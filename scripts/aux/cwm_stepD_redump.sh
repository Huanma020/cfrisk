#!/usr/bin/env bash
# A89 step D: write the missing ab_physd dumps of systems fitted before the physd space existed (no training). usage: cwm_stepD_redump.sh "GPUS"
set -u; cd ~/cfrisk; . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; S=/var/tmp/cfrisk/sysimg; gpus=($1); n=0
for p in $S/ab_phys/img*.npz; do i=$(basename $p .npz); [ -f $S/ab_physd/$i.npz ] && continue; [ -f $S/fits/$i/readout.pt ] || { echo "no readout $i"; continue; }
  while [ $(jobs -rp | wc -l) -ge $(( 2 * ${#gpus[@]} )) ]; do sleep 3; done
  ( REDUMP=1 CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/redump_$i.log 2>&1 && echo "$(date +%T) redumped $i" || echo "$(date +%T) FAILED redump $i" ) & n=$((n+1))
done; wait; echo "$(date +%T) redump pass done: $(ls $S/ab_physd 2>/dev/null | wc -l) physd of $(ls $S/ab_phys | wc -l)"
