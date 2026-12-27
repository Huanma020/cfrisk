#!/usr/bin/env bash
# Deviation A61 (recorded before any scoring): the tagged pipeline runs scripts/proxy_dump.py only for the six
# evaluation tasks, but proxy_dump.py is also the step that saves the world-model checkpoint that dec_dump2.py loads
# (in development it ran for the extra tasks too). This helper runs the SAME tagged scripts for the extra tasks with
# the pipeline's environment: proxy_dump.py (saves wm, writes dump_proxy_final4), feat_v3.py and dec_dump2.py (the last two failed for the same reason). No code change.
cd ~/cfrisk_final4_rn05; export CFRISK_HELDOUT4=1; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; DT=final4; i=0
for s in 50 51 52 53 54; do for t in tool_hang pickcube pushcube stackcube rollball; do
  [ -f $R/dump_dec2_$DT/${t}_s${s}_flip.npz ] && continue
  while ! grep -q "^done $t s$s " logs/final4/final4_gpu.log; do sleep 60; done; sleep 5   # the tagged pipeline has finished this unit
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 10; done
  g=$((i % 4)); i=$((i+1)); echo "fix $t s$s gpu$g $(date +%T)"
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_DUMP=$R/dump_$DT CFRISK_PROXY_DUMP=$R/dump_proxy_$DT CFRISK_DUMP_V3=$R/dump_${DT}_v3 \
           CFRISK_DUMP_DEC2=$R/dump_dec2_$DT CFRISK_PROXY_LOG=results/final4_proxy.jsonl; L=logs/final4/fix_${t}_s$s.log
    $PY scripts/proxy_dump.py --task $t --seed $s > $L 2>&1; $PY scripts/feat_v3.py --task $t --seed $s >> $L 2>&1; $PY scripts/dec_dump2.py --task $t --seed $s >> $L 2>&1; echo "fixed $t s$s $(date +%T) $(tail -1 $L | cut -c1-60)" ) &
done; done; wait; echo FIX DONE $(date +%T); ls $R/dump_dec2_$DT | wc -l
