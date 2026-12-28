#!/usr/bin/env bash
# A72: frozen GPU pipeline (world model, features, gain dump) for Meta-World units. Usage: TASKS="..." SEEDS="..." NG=4 mw_gpu.sh
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
export CFRISK_DATA=$HOME/cfrisk_data/mw/data CFRISK_QDIR=$HOME/cfrisk_data/mw/queries CFRISK_PROXY_LOG=results/mw_proxy_dump.jsonl CFRISK_DUMP_DEC2=$R/dump_dec2mw
mkdir -p $HOME/cfrisk_data/mw/dump_dec2mw logs/mw
for s in $SEEDS; do for t in $TASKS; do
  [ -f $HOME/cfrisk_data/mw/dump_dec2mw/${t}_s${s}_flip.npz ] && continue
  while [ ! -f $CFRISK_QDIR/$t/seed$s/q.npz ]; do sleep 20; done; sleep 20
  while [ $(jobs -rp | wc -l) -ge ${PAR:-8} ]; do sleep 5; done
  g=$((i % ${NG:-4})); i=$((i+1))
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2; L=logs/mw/${t}_s$s.log
    $PY scripts/robot_eval.py --task $t --seed $s --out results/mw_robot_eval.jsonl > $L 2>&1 && $PY scripts/proxy_dump.py --task $t --seed $s >> $L 2>&1 && $PY scripts/feat_v3.py --task $t --seed $s >> $L 2>&1 \
      && $PY scripts/dec_dump2.py --task $t --seed $s >> $L 2>&1 && cp $R/dump_dec2mw/${t}_s${s}_*.npz $HOME/cfrisk_data/mw/dump_dec2mw/ && echo "done $t s$s $(date +%T)" || echo "FAIL $t s$s" ) &
done; done; wait; echo MW GPU DONE $(date +%T)
