#!/usr/bin/env bash
# A89: fit the missing DINOv2-S predictors (seeds 0-2) of the given CWM datasets, three at a time per GPU (rn05; skips existing fits).
# usage: cwm_fits.sh "SEEDS" GPUS DATASET...   e.g. cwm_fits.sh "0 1 2" "0 1 2 3" hand fetch cup
set -u; B=/var/tmp/cfrisk/cwm; L=$HOME/cfrisk/logs/cwm; seeds=$1; gpus=($2); shift 2; cd $B/repo; . ../venv/bin/activate
export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp OMP_NUM_THREADS=4; n=0
for d in "$@"; do for s in $seeds; do k=${d}_dinov2s_cls_h1_s$s
  [ -f $CWM_OUTPUTS/fits/$k/fit.pt ] && continue
  until [ -f $CWM_OUTPUTS/data/$d/features/dinov2s_cls.pt ]; do sleep 20; done
  while [ $(jobs -rp | wc -l) -ge $(( 3 * ${#gpus[@]} )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python $HOME/cfrisk/scripts/cwm_fit.py $d $s > $L/fitx_$k.log 2>&1; tail -n 1 $L/fitx_$k.log | grep -q "^done\|^exists\|^running" && echo "$(date +%T) $(tail -n 1 $L/fitx_$k.log)" || echo "$(date +%T) FAILED fit $k" ) & n=$((n+1))
done; done; wait; echo "$(date +%T) fits done: $*"
