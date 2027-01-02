#!/usr/bin/env bash
# PROTOCOL_BK: one variant dataset (rn05): population + encode (background), factual collection (any number of shards), merge, encode.
# Readouts are the base simulator's. Predictor fits and dumps are started separately (cwm_fits.sh, cwm_ab_inc.py).
# usage: cwm_bk.sh DATASET GPU [NP]
set -u; B=/var/tmp/cfrisk/cwm; export L=$HOME/cfrisk/logs/cwm; export d=${1:?}; g=${2:-0}; NP=${3:-12}; ENC=dinov2s_cls
cd $B/repo || exit 1; . ../venv/bin/activate; mkdir -p $L
export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g
say() { echo "$(date +%F\ %T) $*"; }
exec 9> $B/tmp/lock_$d; flock -n 9 || { say "FAILED $d: already running"; exit 1; }
[ -f $CWM_OUTPUTS/data/$d/features/$ENC.pt ] && [ -f $CWM_OUTPUTS/data/$d/population/features/$ENC.pt ] && { say "exists $d"; exit 0; }
( python experiments/2_data/population.py $d > $L/pop_$d.log 2>&1 && python experiments/2_data/encode.py $d $ENC --population > $L/popenc_$d.log 2>&1 && say population encoded $d || say FAILED population $d ) &
n=$(python experiments/2_data/collect.py $d --list 2>/dev/null | grep -c "shard\|merge")
[ -f $CWM_OUTPUTS/data/$d/rollouts.npz ] || seq 0 $((n-2)) | xargs -P $NP -n 1 bash -c 'python experiments/2_data/collect.py $d --index $0 > $L/collect_${d}_$0.log 2>&1 || echo FAILED collect $d $0'
export OMP_NUM_THREADS=4
python experiments/2_data/collect.py $d --index $((n-1)) > $L/merge_$d.log 2>&1 && python experiments/2_data/encode.py $d $ENC > $L/encode_$d.log 2>&1 && say encoded $d || { say FAILED encode $d; wait; exit 1; }
wait; say dataset done $d
