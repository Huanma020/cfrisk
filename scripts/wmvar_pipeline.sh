#!/usr/bin/env bash
# A31 E3: recompute dumps/proxy/v3 of every task x seed with a world-model variant (queries and twins reused).
# Usage: VARIANTS="small e3 frac25 steps5k" SEEDS="0 1 2 3 4" scripts/wmvar_pipeline.sh   (resumable)
cd "$(dirname "$0")/.."; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
for s in ${SEEDS:-0 1 2 3 4}; do for v in ${VARIANTS:-small e3 frac25 steps5k}; do for t in lift can square pullcube pokecube liftpeg; do
  [ -f $R/dump_v3_$v/${t}_s${s}_flip.npz ] && continue
  while [ ! -f $R/queries/$t/seed$s/q.npz ]; do sleep 60; done
  while [ $(jobs -rp | wc -l) -ge ${NPAR:-4} ]; do sleep 10; done
  g=$((i % 4)); i=$((i+1)); echo "wmvar $v $t s$s gpu$g $(date +%T)"
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_WM_VARIANT=$v CFRISK_DUMP=$R/dump_robot_$v CFRISK_PROXY_DUMP=$R/dump_proxy_$v \
           CFRISK_DUMP_V3=$R/dump_v3_$v CFRISK_PROXY_LOG=results/r1_wmvar_proxy.jsonl
    [ $(ls $R/dump_robot_$v/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/r1_wmvar_eval.jsonl > logs/wmvar_${v}_${t}_s$s.log 2>&1
    [ -f $R/dump_proxy_$v/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s >> logs/wmvar_${v}_${t}_s$s.log 2>&1
    $PY scripts/feat_v3.py --task $t --seed $s >> logs/wmvar_${v}_${t}_s$s.log 2>&1; echo "done $v $t s$s $(date +%T)" ) &
done; done; done; wait; echo WMVAR DONE $(date +%T)
