#!/usr/bin/env bash
# A89 step D data: render the 48 image systems (data/systems_img.json) and encode them (rn05; skips finished systems).
# At most NP collectors and at most MAXF (default 4) systems of raw frames (8.5 GB each) on disk at a time.  usage: cwm_stepD_data.sh [GPU]
set -u; cd ~/cfrisk; S=/var/tmp/cfrisk/sysimg; g=${1:-1}; mkdir -p $S/data logs/sysimg; exec 9> $S/lock_data; flock -n 9 || { echo already running; exit 1; }
ids=$(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))))")
( . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HOME=/var/tmp/cfrisk/cwm/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4
  while :; do n=0; for i in $ids; do [ -f $S/feat/$i.pt ] && n=$((n+1)); done; [ $n -eq $(echo $ids | wc -w) ] && break
    python scripts/sysimg_encode.py $ids >> logs/sysimg/encode.log 2>&1 || echo "$(date +%T) FAILED encode"; sleep 10; done; echo "$(date +%T) all encoded" ) &
for i in $ids; do [ -f $S/feat/$i.pt ] || [ -f $S/data/$i/meta.npz ] && continue
  while [ $(jobs -rp | wc -l) -gt ${NP:-4} ] || [ $(ls $S/data/*/frames.npy 2>/dev/null | wc -l) -ge ${MAXF:-4} ]; do sleep 3; done
  ( MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$(( RANDOM % 4 )) OMP_NUM_THREADS=1 ~/envs/cfrisk-mw/bin/python data/collect_sysimg.py --sys $i > logs/sysimg/collect_$i.log 2>&1 || echo "$(date +%T) FAILED collect $i" ) &
done; wait; echo "$(date +%T) STEP D DATA DONE"
