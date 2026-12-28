#!/usr/bin/env bash
# A89 step A: official CWM pipeline for hand / fetch / cup with DINOv2-S (rn05 only; every command skips finished work).
#   cwm_stepA.sh fit   collect (sharded) -> encode -> readouts, predictors -> (waits for the populations) qualify, score
#   cwm_stepA.sh pop   evaluation populations -> encode     (an interrupted population restarts from zero)
# Env: DS="hand fetch cup"  NP=26 (parallel shards)
set -u; B=/var/tmp/cfrisk/cwm; L=$HOME/cfrisk/logs/cwm; DS=${DS:-hand fetch cup}; NP=${NP:-26}; ENC=dinov2s_cls
cd $B/repo || exit 1; . ../venv/bin/activate; mkdir -p $L $B/outputs
export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
say() { echo "$(date +%F\ %T) $*"; }
D=$CWM_OUTPUTS/data
shard() { export MUJOCO_EGL_DEVICE_ID=$(( $2 % 4 )); python experiments/2_data/collect.py $1 --index $2 > $L/collect_$1_$2.log 2>&1 || echo "$(date +%T) FAILED collect $1 $2"; }
export -f shard; export L
case ${1:?fit or pop} in
fit)
  say collect start; for d in $DS; do [ -f $D/$d/rollouts.npz ] || for i in $(seq 0 31); do echo $d $i; done; done | xargs -r -P $NP -n 2 bash -c 'shard $0 $1'
  g=0; for d in $DS; do ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=6
    python experiments/2_data/collect.py $d --index 32 > $L/merge_$d.log 2>&1 && say merged $d &&
    python experiments/2_data/encode.py $d $ENC > $L/encode_$d.log 2>&1 && say encoded $d &&
    python experiments/3_train/readouts.py $d $ENC > $L/readouts_$d.log 2>&1 && say readouts $d &&
    for i in $(python experiments/3_train/predictors.py final --list | grep -n "^${d}_${ENC}_h1_s" | cut -d: -f1); do python experiments/3_train/predictors.py final --index $((i-1)) > $L/fit_${d}_$i.log 2>&1 && say fit $d item $i || say FAILED fit $d $i; done || say FAILED $d
    until [ -f $D/$d/population/features/$ENC.pt ]; do sleep 30; done
    python experiments/4_evaluate/qualify.py $d $ENC > $L/qualify_$d.log 2>&1 && say qualified $d || say FAILED qualify $d
    i=$(python experiments/4_evaluate/score.py final --list | grep -n "^${d}_${ENC}_h1$" | cut -d: -f1)
    python experiments/4_evaluate/score.py final --index $((i-1)) > $L/score_$d.log 2>&1 && say scored $d || say FAILED score $d ) & g=$((g+1)); done; wait; say fit stage done;;
pop)
  g=0; for d in $DS; do ( export CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g; say population start $d
    python experiments/2_data/population.py $d > $L/pop_$d.log 2>&1 && say population $d && python experiments/2_data/encode.py $d $ENC --population > $L/popenc_$d.log 2>&1 && say population encoded $d || say FAILED population $d ) & g=$((g+1)); done; wait; say pop stage done;;
esac
