#!/usr/bin/env bash
# A95: help the node that runs sysimg240_node.sh with the CWM fits: fit the given systems here (default recipe, shared claims in
# logs/sysimg/claim), dumps to OUT. usage: sysimg_fit_extra.sh "GPUS" PER IN_BASE OUT_BASE "IDS"
set -u; cd ~/cfrisk; gpus=($1); PER=$2; IN=$3; OUT=$4; IDS=$5
. /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 SYSIMG_IN=$IN SYSIMG_OUT=$OUT; n=0
for i in $IDS; do
  [ -d logs/sysimg/claim/$i ] && continue; [ -f $IN/feat/$i.pt ] || { echo "no features $i"; continue; }
  while [ "$(jobs -rp | wc -l)" -ge $(( ${#gpus[@]} * PER )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) &
  n=$((n+1)); sleep 3
done; wait; echo "$(date +%T) extra fits finished"
