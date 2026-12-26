#!/usr/bin/env bash
# PROTOCOL_FINAL3 (seeds 40-49): world models, dumps, proxy events (neighbour, with T_O labels) and v3 features for the
# default world model and the four world-model variants. Requires CFRISK_HELDOUT3=1 and code at tag final-protocol-4.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
SEEDS=${SEEDS:-"40 41 42 43 44 45 46 47 48 49"}
for v in ${WMV:-default small e3 frac25 steps5k}; do [ $v = default ] && v=""; sfx=${v:+_$v}; for s in $SEEDS; do for t in lift can square pullcube pokecube liftpeg; do
  [ -f $R/dump_final3_v3$sfx/${t}_s${s}_flip.npz ] && continue
  while [ ! -f $R/queries/$t/seed$s/q.npz ]; do sleep 60; done
  while [ $(jobs -rp | wc -l) -ge ${NPAR:-4} ]; do sleep 10; done
  g=$((i % 4)); i=$((i+1)); echo "final3 wm='$v' $t s$s gpu$g $(date +%T)"
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_WM_VARIANT=$v CFRISK_DUMP=$R/dump_final3$sfx CFRISK_PROXY_DUMP=$R/dump_proxy_final3$sfx \
           CFRISK_DUMP_V3=$R/dump_final3_v3$sfx CFRISK_PROXY_LOG=results/final3_proxy.jsonl
    [ $(ls $R/dump_final3$sfx/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/final3_robot_eval.jsonl > logs/final3${sfx}_${t}_s$s.log 2>&1
    [ -f $R/dump_proxy_final3$sfx/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s >> logs/final3${sfx}_${t}_s$s.log 2>&1
    $PY scripts/feat_v3.py --task $t --seed $s >> logs/final3${sfx}_${t}_s$s.log 2>&1; echo "done wm='$v' $t s$s $(date +%T)" ) &
done; done; done; wait; echo FINAL3 PIPELINE DONE $(date +%T)
