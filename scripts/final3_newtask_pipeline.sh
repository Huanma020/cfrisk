#!/usr/bin/env bash
# PROTOCOL_FINAL3 E (seeds 40-44, five new target tasks, default world model): dumps, proxy events, v3 features.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
for s in ${SEEDS:-40 41 42 43 44}; do for t in tool_hang pickcube pushcube stackcube rollball; do
  [ -f $R/dump_final3n_v3/${t}_s${s}_flip.npz ] && continue
  while [ ! -f $R/queries/$t/seed$s/q.npz ]; do sleep 60; done
  while [ $(jobs -rp | wc -l) -ge ${NPAR:-4} ]; do sleep 10; done
  g=$((i % 4)); i=$((i+1)); echo "final3n $t s$s gpu$g $(date +%T)"
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_DUMP=$R/dump_final3n CFRISK_PROXY_DUMP=$R/dump_proxy_final3n \
           CFRISK_DUMP_V3=$R/dump_final3n_v3 CFRISK_PROXY_LOG=results/final3_proxy.jsonl
    [ $(ls $R/dump_final3n/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/final3_robot_eval.jsonl > logs/final3n_${t}_s$s.log 2>&1
    [ -f $R/dump_proxy_final3n/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s >> logs/final3n_${t}_s$s.log 2>&1
    $PY scripts/feat_v3.py --task $t --seed $s >> logs/final3n_${t}_s$s.log 2>&1; echo "done $t s$s $(date +%T)" ) &
done; done; wait; echo FINAL3N PIPELINE DONE $(date +%T)
