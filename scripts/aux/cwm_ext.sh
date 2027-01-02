#!/usr/bin/env bash
# PROTOCOL_EXT: one benchmark dataset end to end with DINOv2-S (rn05): population + encode (background), factual collection,
# encode, readouts; predictor fits are started separately with cwm_fits.sh.  usage: cwm_ext.sh DATASET GPU [NP]
set -u; B=/var/tmp/cfrisk/cwm; export L=$HOME/cfrisk/logs/cwm; export d=${1:?}; g=${2:-0}; NP=${3:-12}; ENC=dinov2s_cls
cd $B/repo || exit 1; . ../venv/bin/activate; mkdir -p $L
export CWM_OUTPUTS=$B/outputs HF_HOME=$B/hf HF_HUB_OFFLINE=1 TMPDIR=$B/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g
say() { echo "$(date +%F\ %T) $*"; }
exec 9> $B/tmp/lock_$d; flock -n 9 || { say "FAILED $d: already running"; exit 1; }
pd=$(python -c "from cwm import registry; print(registry.dataset('$d')['population'])")
[ "$pd" = "$d" ] && ( python experiments/2_data/population.py $d > $L/pop_$d.log 2>&1 && say population $d && python experiments/2_data/encode.py $d $ENC --population > $L/popenc_$d.log 2>&1 && say population encoded $d || say FAILED population $d ) &
[ -f $CWM_OUTPUTS/data/$d/rollouts.npz ] || seq 0 31 | xargs -P $NP -n 1 bash -c 'python experiments/2_data/collect.py $d --index $0 > $L/collect_${d}_$0.log 2>&1 || echo FAILED collect $d $0'
export OMP_NUM_THREADS=4
python experiments/2_data/collect.py $d --index 32 > $L/merge_$d.log 2>&1 && python experiments/2_data/encode.py $d $ENC > $L/encode_$d.log 2>&1 && say encoded $d || { say FAILED encode $d; wait; exit 1; }
rd=$(python -c "from cwm import registry; print(registry.dataset('$d')['readouts'])")
[ "$rd" = "$d" ] && { python experiments/3_train/readouts.py $d $ENC > $L/readouts_$d.log 2>&1 && say readouts $d || say FAILED readouts $d; }
wait; say dataset done $d
