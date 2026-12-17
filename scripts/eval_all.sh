#!/usr/bin/env bash
# GPU side: as each q.npz appears, train the world model and evaluate (4 concurrent, one per GPU). Skips done lines.
cd "$(dirname "$0")/.."; PY=~/.conda/envs/qcpu/bin/python; export OMP_NUM_THREADS=2; i=0
for s in ${SEEDS:-0 1 2}; do for t in ${ALL_TASKS:-lift can square pullcube pokecube liftpeg}; do
  if grep -q "\"exp\": \"robot_eval\", \"task\": \"$t\", \"seed\": $s," results/robot_eval.jsonl 2>/dev/null; then echo "skip $t s$s"; continue; fi
  while [ ! -f /var/tmp/cfrisk/queries/$t/seed$s/q.npz ]; do sleep 30; done; sleep 5
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 10; done
  g=$((i % 4)); i=$((i+1)); echo "start $t s$s gpu$g $(date +%T)"
  (CUDA_VISIBLE_DEVICES=$g $PY scripts/robot_eval.py --task $t --seed $s > logs/eval_${t}_s$s.log 2>&1; tail -1 logs/eval_${t}_s$s.log) &
done; done; wait; echo EVAL DONE $(date +%T)
