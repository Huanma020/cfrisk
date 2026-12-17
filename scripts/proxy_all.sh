#!/usr/bin/env bash
# M8: proxy dumps for dev seeds (default tune split 0-4), 4 GPUs, resumable.
cd "$(dirname "$0")/.."; PY=~/.conda/envs/qcpu/bin/python; export OMP_NUM_THREADS=2; i=0
for s in ${SEEDS:-0 1 2 3 4}; do for t in lift can square pullcube pokecube liftpeg; do
  [ -f /var/tmp/cfrisk/dump_proxy/${t}_s$s.npz ] && { echo "skip $t s$s"; continue; }
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 5; done
  g=$((i % 4)); i=$((i+1)); echo "start $t s$s gpu$g $(date +%T)"
  (CUDA_VISIBLE_DEVICES=$g $PY scripts/proxy_dump.py --task $t --seed $s > logs/proxy_${t}_s$s.log 2>&1; tail -1 logs/proxy_${t}_s$s.log | cut -c1-160) &
done; done; wait; echo PROXY DONE $(date +%T)
