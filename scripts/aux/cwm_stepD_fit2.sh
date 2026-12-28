#!/usr/bin/env bash
# A89 step D: extra worker for image-system fits (no lock; systems are shared through logs/sysimg/claim). usage: cwm_stepD_fit2.sh "GPUS" [PER]
set -u; cd ~/cfrisk; . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; S=/var/tmp/cfrisk/sysimg; gpus=($1); per=${2:-3}; n=0
ids=$(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))))")
for pass in 1 2 3 4 5 6; do for i in $ids; do [ -f $S/ab_phys/$i.npz ] || [ -d logs/sysimg/claim/$i ] || [ ! -f $S/feat/$i.pt ] && continue
  while [ $(jobs -rp | wc -l) -ge $(( per * ${#gpus[@]} )) ]; do sleep 5; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) & n=$((n+1)); sleep 3
done; [ $(ls logs/sysimg/claim | wc -l) -ge 48 ] && break; sleep 120; done; wait; echo "$(date +%T) worker2 done"
