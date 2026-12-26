#!/usr/bin/env bash
# PROTOCOL_FINAL3 addendum (F-H): temporal proxy events (plain and v3) of the target tasks, needed by the zero-label
# members. Six evaluation tasks on seeds 40-49 and the five new tasks on seeds 40-44. Run after final3_pipeline.sh /
# final3_newtask_pipeline.sh (uses their world models). DT/SEEDS/TASKS are overridden only in the dev rehearsal.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; DT=${DT:-final3}; i=0
run() { d=$1; shift; for s in $SEEDS_; do for t in "$@"; do
  while [ $(jobs -rp | wc -l) -ge ${NPAR:-4} ]; do sleep 5; done; g=$((i % 4)); i=$((i+1))
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_PROXY_MODE=temporal CFRISK_PROXY_LOG=results/final3b_proxy.jsonl
    [ -f $R/dump_proxy_temp_$d/${t}_s$s.npz ] || CFRISK_PROXY_DUMP=$R/dump_proxy_temp_$d $PY scripts/proxy_dump.py --task $t --seed $s > logs/final3b_${t}_s$s.log 2>&1
    [ -f $R/dump_proxy_temp_v3_$d/${t}_s$s.npz ] || CFRISK_PROXY_V3=1 CFRISK_PROXY_DUMP=$R/dump_proxy_temp_v3_$d $PY scripts/proxy_dump.py --task $t --seed $s >> logs/final3b_${t}_s$s.log 2>&1
    echo "done $d $t s$s $(date +%T)" ) &
  done; done; wait; }
if [ "${PART:-six}" = six ]; then SEEDS_=${SEEDS:-"40 41 42 43 44 45 46 47 48 49"}; run $DT ${TASKS:-lift can square pullcube pokecube liftpeg}
else SEEDS_=${SEEDS:-"40 41 42 43 44"}; run ${DT}n ${TASKS:-tool_hang pickcube pushcube stackcube rollball}; fi
echo FINAL3B PIPELINE ${PART:-six} DONE $(date +%T)
