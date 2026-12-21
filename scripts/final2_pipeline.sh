#!/usr/bin/env bash
# PROTOCOL_FINAL2: held-out seeds 30-39 (data already generated at tag heldout2-data) -> query dumps (dump_final2),
# neighbour proxies (dump_proxy_final2), v3 (dump_final2_v3), temporal proxies (dump_proxy_temp_final2), temporal+v3
# proxies (dump_proxy_temp_v3_final2), decision dumps (dump_dec_final2). Requires tag final-protocol-3 and
# CFRISK_HELDOUT2=1 (code/heldout_guard.py). Resumable: every step skips outputs that exist.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT2=1 SEEDS="30 31 32 33 34 35 36 37 38 39" OMP_NUM_THREADS=2
V=/var/tmp/cfrisk; PY=~/.conda/envs/qcpu/bin/python; export CFRISK_DUMP=$V/dump_final2
scripts/eval_all.sh > logs/final2_eval.log 2>&1 &
post() {   # task seed gpu
  t=$1; s=$2; g=$3; L=logs/final2_post_${t}_s$s.log
  until [ $(ls $V/dump_final2/${t}_s${s}_*.npz 2>/dev/null | wc -l) -eq 4 ]; do sleep 60; done
  [ -f $V/dump_proxy_final2/${t}_s$s.npz ] || CUDA_VISIBLE_DEVICES=$g CFRISK_PROXY_DUMP=$V/dump_proxy_final2 $PY scripts/proxy_dump.py --task $t --seed $s >> $L 2>&1
  [ -f $V/dump_final2_v3/${t}_s${s}_flip.npz ] || CUDA_VISIBLE_DEVICES=$g CFRISK_DUMP_V3=$V/dump_final2_v3 $PY scripts/feat_v3.py --task $t --seed $s >> $L 2>&1
  [ -f $V/dump_proxy_temp_final2/${t}_s$s.npz ] || CUDA_VISIBLE_DEVICES=$g CFRISK_PROXY_MODE=temporal CFRISK_PROXY_DUMP=$V/dump_proxy_temp_final2 $PY scripts/proxy_dump.py --task $t --seed $s >> $L 2>&1
  [ -f $V/dump_proxy_temp_v3_final2/${t}_s$s.npz ] || CUDA_VISIBLE_DEVICES=$g CFRISK_PROXY_MODE=temporal CFRISK_PROXY_V3=1 CFRISK_PROXY_DUMP=$V/dump_proxy_temp_v3_final2 $PY scripts/proxy_dump.py --task $t --seed $s >> $L 2>&1
  [ -f $V/dump_dec_final2/${t}_s${s}_flip.npz ] || CUDA_VISIBLE_DEVICES=$g CFRISK_DUMP_V3=$V/dump_final2_v3 CFRISK_DUMP_DEC=$V/dump_dec_final2 $PY scripts/dec_dump.py --task $t --seed $s >> $L 2>&1
  echo "post $t s$s $(date +%T)"
}
i=0; for s in $SEEDS; do for t in lift can square pullcube pokecube liftpeg; do echo "$t $s $((i % 4))"; i=$((i+1)); done; done > logs/final2_jobs.txt
for g in 0 1 2 3; do (grep " $g$" logs/final2_jobs.txt | while read t s gg; do post $t $s $g; done) & done
wait; echo FINAL2 PIPELINE DONE $(date +%T)
