#!/usr/bin/env bash
# A93: image versions of all 240 systems (data/systems_img.json) with the CWM predictor: render, encode, fit + dump, state model on
# the same data. Node-local /var/tmp/cfrisk/sysimg on the node it runs on; idempotent (finished systems are skipped).
# usage: sysimg240_node.sh "GPUS" [NP collectors] [MAXF raw-frame systems on disk] [PER fits per GPU]
set -u; cd ~/cfrisk; S=/var/tmp/cfrisk/sysimg; gpus=($1); NP=${2:-10}; MAXF=${3:-16}; PER=${4:-3}; mkdir -p $S/{data,feat,fits,ab_feat,ab_phys,ab_physd,state/data,state/ab} logs/sysimg
exec 9> $S/lock_240; flock -n 9 || { echo already running; exit 1; }
ids=$(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))))"); N=$(echo $ids | wc -w)
cnt() { ls $S/$1 2>/dev/null | wc -l; }
( for i in $ids; do [ -f $S/feat/$i.pt ] || [ -f $S/data/$i/meta.npz ] || [ -f $S/ab_phys/$i.npz ] && continue       # collectors
    while [ $(jobs -rp | wc -l) -ge $NP ] || [ $(ls $S/data/*/frames.npy 2>/dev/null | wc -l) -ge $MAXF ]; do sleep 3; done
    ( MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${gpus[$(( RANDOM % ${#gpus[@]} ))]} OMP_NUM_THREADS=1 ~/envs/cfrisk-mw/bin/python data/collect_sysimg.py --sys $i > logs/sysimg/collect_$i.log 2>&1 || echo "$(date +%T) FAILED collect $i" ) &
  done; wait; echo "$(date +%T) collection done" ) &
( while :; do n=0; for i in $ids; do [ -f $S/feat/$i.pt ] || [ -f $S/ab_phys/$i.npz ] && n=$((n+1)); done; [ $n -ge $N ] && break       # encoders
    bash scripts/aux/cwm_stepD_enc.sh ${gpus[@]} > /dev/null 2>&1; sleep 15; done; echo "$(date +%T) all encoded" ) &
( . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; n=0                                   # CWM predictor fits + dumps
  while [ $(cnt ab_phys) -lt $N ]; do for i in $ids; do [ -f $S/ab_phys/$i.npz ] || [ ! -f $S/feat/$i.pt ] && continue
      [ -d logs/sysimg/claim/$i ] && [ $(( $(date +%s) - $(stat -c %Y logs/sysimg/claim/$i) )) -lt 5400 ] && continue
      while [ $(jobs -rp | wc -l) -ge $(( PER * ${#gpus[@]} )) ]; do sleep 5; done
      ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) & n=$((n+1)); sleep 2
    done; sleep 60; done; wait; echo "$(date +%T) fits done" ) &
( export SYSFILE=data/systems_img.json CFRISK_SYS_BASE=$S/state; n=0                                                        # state world model on the same data
  while [ $(cnt state/ab) -lt $N ]; do for i in $ids; do [ -f $S/state/ab/$i.npz ] || [ ! -f $S/data/$i/meta.npz ] && continue; ln -sf $S/data/$i/meta.npz $S/state/data/$i.npz
      while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 3; done
      ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab.py --sys $i > logs/sysimg/state_$i.log 2>&1 || echo "$(date +%T) FAILED state $i" ) & n=$((n+1))
    done; wait; sleep 60; done; echo "$(date +%T) state models done" ) &
wait; echo "$(date +%T) ALL DONE: feat $(cnt feat) ab_phys $(cnt ab_phys) ab_physd $(cnt ab_physd) state $(cnt state/ab)"
