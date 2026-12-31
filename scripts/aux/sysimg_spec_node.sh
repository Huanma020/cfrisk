#!/usr/bin/env bash
# Image systems of any specification file with the CWM predictor: render, encode, fit + dump, state model on the same data.
# Same four stages as sysimg240_node.sh, with the specification file, the output base and the share of systems as arguments.
# usage: IMGFILE=data/x.json S=/path/base sysimg_spec_node.sh "GPUS" K NN [NP collectors] [MAXF raw-frame systems] [PER fits per GPU]
#   optional: COLPY / COLSCRIPT (collector interpreter and script; default Meta-World), NOSTATE=1 (skip the state models).
#   handles the systems whose index i in the file satisfies i % NN == K. Idempotent (finished systems are skipped).
set -u; cd ~/cfrisk; : ${IMGFILE:?} ${S:?}; gpus=($1); K=$2; NN=$3; NP=${4:-10}; MAXF=${5:-16}; PER=${6:-3}; mkdir -p $S/{data,feat,fits,ab_feat,ab_phys,ab_physd,state/data,state/ab} logs/sysimg
export IMGFILE CFRISK_SYSIMG=$S/data SYSIMG_IN=$S; exec 9> $S/lock_spec; flock -n 9 || { echo already running; exit 1; }
ids=$(~/envs/cfrisk-gbdt/bin/python -c "import json,os;print(' '.join(s['id'] for i,s in enumerate(json.load(open(os.environ['IMGFILE']))) if i % $NN == $K))"); N=$(echo $ids | wc -w); echo "$(date +%T) $(hostname -s): $N systems, base $S"
cnt() { ls $S/$1 2>/dev/null | wc -l; }
( for i in $ids; do [ -f $S/feat/$i.pt ] || [ -f $S/data/$i/meta.npz ] || [ -f $S/ab_phys/$i.npz ] && continue       # collectors
    while [ $(jobs -rp | wc -l) -ge $NP ] || [ $(ls $S/data/*/frames.npy 2>/dev/null | wc -l) -ge $MAXF ]; do sleep 3; done
    ( MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${gpus[$(( RANDOM % ${#gpus[@]} ))]} OMP_NUM_THREADS=1 ${COLPY:-$HOME/envs/cfrisk-mw/bin/python} ${COLSCRIPT:-data/collect_sysimg.py} --sys $i > logs/sysimg/collect_$i.log 2>&1 || echo "$(date +%T) FAILED collect $i" ) &
  done; wait; echo "$(date +%T) collection done" ) &
( . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HOME=/var/tmp/cfrisk/cwm/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4                 # encoders
  while :; do todo=(); n=0; for i in $ids; do if [ -f $S/feat/$i.pt ] || [ -f $S/ab_phys/$i.npz ]; then n=$((n+1)); elif [ -f $S/data/$i/meta.npz ]; then todo+=($i); fi; done; [ $n -ge $N ] && break
    k=0; for g in ${gpus[@]}; do sel=(); for j in "${!todo[@]}"; do [ $(( j % ${#gpus[@]} )) -eq $k ] && sel+=(${todo[$j]}); done; k=$((k+1))
      [ ${#sel[@]} -gt 0 ] && CUDA_VISIBLE_DEVICES=$g python scripts/sysimg_encode.py "${sel[@]}" >> logs/sysimg/encode_spec_$(hostname -s)_$g.log 2>&1 & done; wait; sleep 15; done; echo "$(date +%T) all encoded" ) &
( . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; n=0                                   # CWM predictor fits + dumps
  while [ $(cnt ab_phys) -lt $N ]; do for i in $ids; do [ -f $S/ab_phys/$i.npz ] || [ ! -f $S/feat/$i.pt ] && continue
      [ -d logs/sysimg/claim/$i ] && [ $(( $(date +%s) - $(stat -c %Y logs/sysimg/claim/$i) )) -lt 5400 ] && continue
      while [ $(jobs -rp | wc -l) -ge $(( PER * ${#gpus[@]} )) ]; do sleep 5; done
      ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i" || echo "$(date +%T) FAILED ab $i" ) & n=$((n+1)); sleep 2
    done; sleep 60; done; wait; echo "$(date +%T) fits done" ) &
( export SYSFILE=$IMGFILE CFRISK_SYS_BASE=$S/state; n=0                                                                    # state world model on the same data
  while [ "${NOSTATE:-0}" != 1 ] && [ $(cnt state/ab) -lt $N ]; do for i in $ids; do [ -f $S/state/ab/$i.npz ] || [ ! -f $S/data/$i/meta.npz ] && continue; ln -sf $S/data/$i/meta.npz $S/state/data/$i.npz
      while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 3; done
      ( CUDA_VISIBLE_DEVICES=${gpus[$(( n % ${#gpus[@]} ))]} OMP_NUM_THREADS=2 ~/.conda/envs/qcpu/bin/python scripts/sys_ab.py --sys $i > logs/sysimg/state_$i.log 2>&1 || echo "$(date +%T) FAILED state $i" ) & n=$((n+1))
    done; wait; sleep 60; done; echo "$(date +%T) state models done" ) &
wait; echo "$(date +%T) ALL DONE: feat $(cnt feat) ab_phys $(cnt ab_phys) ab_physd $(cnt ab_physd) state $(cnt state/ab)"
