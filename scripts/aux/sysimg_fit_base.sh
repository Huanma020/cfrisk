#!/usr/bin/env bash
# Fit + dump (scripts/sysimg_ab.py) for every system of $IMGFILE that has features under base $S and no dump yet.
# usage: IMGFILE=... S=/path/base TAG=_x sysimg_fit_base.sh "GPUS" [PER fits per GPU]     (TAG separates claims and the results file)
set -u; cd ~/cfrisk; : ${IMGFILE:?} ${S:?} ${TAG:?}; gpus=($1); PER=${2:-3}; export IMGFILE SYSIMG_IN=$S TAG HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; . /var/tmp/cfrisk/cwm/venv/bin/activate; n=0
for f in $S/feat/*.pt; do i=$(basename $f .pt); [ -f $S/ab_phys/$i.npz ] && continue
  while [ $(jobs -rp | wc -l) -ge $(( PER * ${#gpus[@]} )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab${TAG}_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) & n=$((n+1)); sleep 2
done; wait; echo "$(date +%T) ALL DONE $(hostname -s): $(ls $S/ab_physd 2>/dev/null | wc -l) dumps"
