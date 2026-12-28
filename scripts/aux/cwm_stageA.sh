#!/usr/bin/env bash
# A89 stage A for one CWM dataset (run on rn05): factual collection (shards in parallel) -> encode -> population ->
# encode population -> readouts -> three DINOv2-S predictor seeds -> official score. Every step skips finished work.
# usage: D=hand PI="4 5 6" GPU=0 NP=30 bash scripts/aux/cwm_stageA.sh     (PI = 0-based indices in `predictors.py final --list`)
set -u; D=${D:?}; ENC=${ENC:-dinov2s_cls}; NP=${NP:-30}
cd /var/tmp/cfrisk/cwm/repo && . ../venv/bin/activate
export CWM_OUTPUTS=/var/tmp/cfrisk/cwm/outputs HF_HOME=/var/tmp/cfrisk/cwm/hf MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_EGL_DEVICE_ID=${GPU:-0} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=/var/tmp/cfrisk/cwm/logs/$D; mkdir -p $L; t0=$(date +%s); say(){ echo "[$D] $1 $(( $(date +%s)-t0 )) s $(date +%T)"; }
n=$(python experiments/2_data/collect.py $D --list | wc -l)
for i in $(seq 0 $((n-2))); do
  while [ $(jobs -rp | wc -l) -ge $NP ]; do sleep 2; done
  python experiments/2_data/collect.py $D --index $i > $L/collect_$i.log 2>&1 &
done; wait; say shards
python experiments/2_data/collect.py $D --index $((n-1)) > $L/collect_merge.log 2>&1 || { say MERGE_FAILED; exit 1; }; say merge
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
python experiments/2_data/encode.py $D $ENC > $L/encode.log 2>&1 || { say ENCODE_FAILED; exit 1; }; say encode
python experiments/2_data/population.py $D > $L/population.log 2>&1 || { say POP_FAILED; exit 1; }; say population
python experiments/2_data/encode.py $D $ENC --population > $L/encode_pop.log 2>&1 || { say ENCPOP_FAILED; exit 1; }; say encode_pop
python experiments/3_train/readouts.py $D $ENC > $L/readouts.log 2>&1 || { say READOUT_FAILED; exit 1; }; say readouts
for i in ${PI:-}; do python experiments/3_train/predictors.py final --index $i > $L/pred_$i.log 2>&1 || say PRED_${i}_FAILED; say pred_$i; done
say STAGE_A_DONE; du -sh $CWM_OUTPUTS/data/$D
