#!/usr/bin/bash
# A94: refit image systems with a longer predictor history (scripts/sysimg_ab.py, HIST). One node.
# VAR=HID VT=w varies the predictor width instead (tags _w256 ...); VAR=WD VT=wd the weight decay.
# usage: sysimg_hist_node.sh "GPUS" PER IN_BASE OUT_ROOT "HISTS" "IDS"     (claims in logs/sysimg/claim_h$H are shared across nodes)
set -u; cd ~/cfrisk; gpus=($1); PER=$2; IN=$3; OUT=$4; HISTS=$5; IDS=$6; mkdir -p logs/sysimg/hist
. /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 SYSIMG_IN=$IN SAVEFIT=${SAVEFIT:-0}
n=0
for h in $HISTS; do for i in $IDS; do
  [ -e logs/sysimg/claim_${VT:-h}$h/$i ] && continue
  while [ "$(jobs -rp | wc -l)" -ge $(( ${#gpus[@]} * PER )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} env SYSIMG_OUT=$OUT/${VT:-h}$h TAG=_${VT:-h}$h ${VAR:-HIST}=$h python scripts/sysimg_ab.py $i > logs/sysimg/hist/${VT:-h}${h}_$i.log 2>&1 && echo "$(date +%T) done ${VT:-h}$h $i" || echo "$(date +%T) FAILED ${VT:-h}$h $i" ) &
  n=$((n+1)); sleep 3
done; done; wait; echo "$(date +%T) node finished"
