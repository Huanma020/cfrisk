#!/usr/bin/env bash
# A89 step D: the state world model (scripts/sys_ab.py, unchanged) on the episodes and queries of the image systems (rn05; skips finished).
cd ~/cfrisk; S=/var/tmp/cfrisk/sysimg; mkdir -p $S/state/data $S/state/ab logs/sysimg; export SYSFILE=data/systems_img.json CFRISK_SYS_BASE=$S/state; gpus=(${1:-0 1}); n=0
for i in $(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))))"); do
  [ -f $S/state/ab/$i.npz ] && continue; until [ -f $S/data/$i/meta.npz ]; do sleep 20; done; ln -sf $S/data/$i/meta.npz $S/state/data/$i.npz
  while [ $(jobs -rp | wc -l) -ge ${PAR:-6} ]; do sleep 3; done
  ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab.py --sys $i > logs/sysimg/state_$i.log 2>&1 || echo "$(date +%T) FAILED state $i" ) & n=$((n+1))
done; wait; echo "$(date +%T) STEP D STATE DONE: $(ls $S/state/ab/*.npz | wc -l) systems"
