#!/usr/bin/env bash
# PROTOCOL_FINAL4 (seeds 50-59 of the six evaluation tasks, 50-54 of the five extra tasks): data, world models, dumps,
# neighbour proxy events (six tasks), v3 features, decision dump (dump_dec2). Requires CFRISK_HELDOUT4=1 and code at
# tag final-protocol-6 (enforced by code/heldout_guard.py for every seed >= 50). Resumable.
# DT / S6 / SX are overridden only in the dev rehearsal.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT4=1; SIM=~/envs/cfrisk-sim/bin/python; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk
DT=${DT:-final4}; S6=${S6:-"50 51 52 53 54 55 56 57 58 59"}; SX=${SX:-"50 51 52 53 54"}
SIX="lift can square pullcube pokecube liftpeg"; EXT="tool_hang pickcube pushcube stackcube rollball"
jobs_list() { for s in $S6; do for t in $SIX; do echo $t $s; done; done; for s in $SX; do for t in $EXT; do echo $t $s; done; done; }
tp() { case $1 in lift|can|square|tool_hang) echo $R/data/$1/trans.npz;; *) echo $R/data/$1/seed$2/trans.npz;; esac; }
collect() { jobs_list | while read t s; do
  [ -f $(tp $t $s) ] || { echo "collect $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/collect.py --task $t --seed $s --log results/final4_data_collect.jsonl 2>&1 | tail -1 | cut -c1-200; }
  done; echo COLLECT DONE $(date +%T); }
queries() { jobs_list | while read t s; do
  q=$R/queries/$t/seed$s/q.npz; [ -f $q ] && continue
  while [ ! -f $(tp $t $s) ]; do sleep 30; done; sleep 45
  echo "queries $t s$s $(date +%T)"; OMP_NUM_THREADS=1 $SIM data/queries.py --task $t --seed $s --log results/final4_queries.jsonl 2>&1 | tail -1 | cut -c1-200
  done; echo QUERIES DONE $(date +%T); }
gpu() { i=0
  while read t s <&3; do
    [ -f $R/dump_dec2_$DT/${t}_s${s}_flip.npz ] && continue
    while [ ! -f $R/queries/$t/seed$s/q.npz ]; do sleep 30; done; sleep 5
    while [ $(jobs -rp | wc -l) -ge ${NPAR:-4} ]; do sleep 10; done
    g=$((i % 4)); i=$((i+1)); echo "gpu $t s$s gpu$g $(date +%T)"
    ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_DUMP=$R/dump_$DT CFRISK_PROXY_DUMP=$R/dump_proxy_$DT CFRISK_DUMP_V3=$R/dump_${DT}_v3 \
             CFRISK_DUMP_DEC2=$R/dump_dec2_$DT CFRISK_PROXY_LOG=results/final4_proxy.jsonl; L=logs/final4/${DT}_${t}_s$s.log
      [ $(ls $R/dump_$DT/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ] || $PY scripts/robot_eval.py --task $t --seed $s --out results/final4_robot_eval.jsonl > $L 2>&1
      case " $SIX " in *" $t "*) [ -f $R/dump_proxy_$DT/${t}_s${s}.npz ] || $PY scripts/proxy_dump.py --task $t --seed $s >> $L 2>&1;; esac
      [ -f $R/dump_${DT}_v3/${t}_s${s}_flip.npz ] || $PY scripts/feat_v3.py --task $t --seed $s >> $L 2>&1
      $PY scripts/dec_dump2.py --task $t --seed $s >> $L 2>&1; echo "done $t s$s $(date +%T)" ) &
  done 3< <(jobs_list); wait; echo GPU DONE $(date +%T); }
mkdir -p logs/final4
collect > logs/final4/${DT}_collect.log 2>&1 & queries > logs/final4/${DT}_queries.log 2>&1 & gpu > logs/final4/${DT}_gpu.log 2>&1 & wait
echo FINAL4 PIPELINE DONE $(date +%T); ls $R/dump_dec2_$DT | wc -l
