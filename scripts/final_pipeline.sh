#!/usr/bin/env bash
# PROTOCOL_FINAL: held-out seeds 20-29 data -> dumps (dump_final), proxy events (dump_proxy_final), v3 (dump_final_v3).
# Requires tag final-protocol and CFRISK_HELDOUT=1 (code/heldout_guard.py). Resumable.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT=1 SEEDS="20 21 22 23 24 25 26 27 28 29"
export CFRISK_DUMP=/var/tmp/cfrisk/dump_final CFRISK_PROXY_DUMP=/var/tmp/cfrisk/dump_proxy_final CFRISK_DUMP_V3=/var/tmp/cfrisk/dump_final_v3
MS_TASKS="pullcube pokecube liftpeg" RM_TASKS=" " scripts/collect_all.sh > logs/final_collect.log 2>&1 &
scripts/queries_all.sh > logs/final_queries.log 2>&1 &
scripts/eval_all.sh > logs/final_eval.log 2>&1 &
# proxy + v3 as soon as each eval dump is complete
PY=~/.conda/envs/qcpu/bin/python; i=0
for s in $SEEDS; do for t in lift can square pullcube pokecube liftpeg; do
  until [ $(ls $CFRISK_DUMP/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ]; do sleep 60; done
  [ -f $CFRISK_DUMP_V3/${t}_s${s}_flip.npz ] && continue
  g=$((i % 4)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 $PY scripts/proxy_dump.py --task $t --seed $s > logs/final_proxy_${t}_s$s.log 2>&1
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 $PY scripts/feat_v3.py --task $t --seed $s >> logs/final_proxy_${t}_s$s.log 2>&1
  echo "proxy+v3 $t s$s $(date +%T)"
done; done; wait; echo FINAL PIPELINE DONE $(date +%T)
