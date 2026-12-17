#!/usr/bin/env bash
# M7: recompute seed-0 dumps of the 4 tasks evaluated before feature set v2.
cd "$(dirname "$0")/.."; PY=~/.conda/envs/qcpu/bin/python; export OMP_NUM_THREADS=2
(CUDA_VISIBLE_DEVICES=1 $PY scripts/robot_eval.py --task lift --seed 0 > logs/eval_lift_s0_v2.log 2>&1; CUDA_VISIBLE_DEVICES=1 $PY scripts/robot_eval.py --task square --seed 0 > logs/eval_square_s0_v2.log 2>&1) &
(CUDA_VISIBLE_DEVICES=2 $PY scripts/robot_eval.py --task can --seed 0 > logs/eval_can_s0_v2.log 2>&1; CUDA_VISIBLE_DEVICES=2 $PY scripts/robot_eval.py --task pullcube --seed 0 > logs/eval_pullcube_s0_v2.log 2>&1) &
wait; echo RERUN DONE $(date +%T)
