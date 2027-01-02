#!/usr/bin/env bash
# A113 pilot on rn03: 8 workers over 4 GPUs. usage: strong_pilot_run.sh "ids"
cd ~/cfrisk; . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; ids=($1)
for w in 0 1 2 3 4 5 6 7; do sel=(); for j in "${!ids[@]}"; do [ $(( j % 8 )) -eq $w ] && sel+=(${ids[$j]}); done
  CUDA_VISIBLE_DEVICES=$(( w % 4 )) python scripts/strong_pilot.py "${sel[@]}" > logs/a113/pilot_$w.log 2>&1 & done; wait; echo done
