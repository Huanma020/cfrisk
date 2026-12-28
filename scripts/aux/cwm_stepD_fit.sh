#!/usr/bin/env bash
# A89 step D: predictors + alpha-beta dump for every encoded image system (rn05; skips finished; PER per GPU in parallel).
# Waits for systems still being rendered. usage: cwm_stepD_fit.sh "GPUS"
set -u; cd ~/cfrisk; . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; S=/var/tmp/cfrisk/sysimg; gpus=(${1:-0 1 2 3}); n=0; mkdir -p logs/sysimg
exec 9> $S/lock_fit; flock -n 9 || { echo already running; exit 1; }
for i in $(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))))"); do
  [ -f $S/ab_phys/$i.npz ] && continue
  until [ -f $S/feat/$i.pt ]; do sleep 20; done
  while [ $(jobs -rp | wc -l) -ge $(( ${PER:-3} * ${#gpus[@]} )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) & n=$((n+1))
done; wait; echo "$(date +%T) STEP D FIT DONE: $(ls $S/ab_phys/*.npz | wc -l) systems"
