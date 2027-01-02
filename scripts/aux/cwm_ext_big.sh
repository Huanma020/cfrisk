#!/usr/bin/env bash
# PROTOCOL_EXT: factual collection with any number of shards (population and readouts shared with another dataset), encode.
# usage: cwm_ext_big.sh DATASET GPU [NP]
set -u; B=/var/tmp/cfrisk/cwm; export L=$HOME/cfrisk/logs/cwm; export d=${1:?}; g=${2:-0}; NP=${3:-12}; ENC=dinov2s_cls
cd $B/repo || exit 1; . ../venv/bin/activate
export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g
n=$(python experiments/2_data/collect.py $d --list 2>/dev/null | grep -c "shard\|merge"); echo "$(date +%T) $d: $n items (last = merge)"
[ -f $CWM_OUTPUTS/data/$d/rollouts.npz ] || seq 0 $((n-2)) | xargs -P $NP -n 1 bash -c 'python experiments/2_data/collect.py $d --index $0 > $L/collect_${d}_$0.log 2>&1 || echo FAILED collect $d $0'
export OMP_NUM_THREADS=4
python experiments/2_data/collect.py $d --index $((n-1)) > $L/merge_$d.log 2>&1 && python experiments/2_data/encode.py $d $ENC > $L/encode_$d.log 2>&1 && echo "$(date +%T) encoded $d" || echo "$(date +%T) FAILED encode $d"
