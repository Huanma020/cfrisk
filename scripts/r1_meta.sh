#!/usr/bin/env bash
# Round 1 detector runs on the rebuilt dev data (A31). SPLIT=tune|check. Logs: results/r1_meta.jsonl
cd "$(dirname "$0")/.."; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; SP=${SPLIT:-tune}; L=results/r1_meta.jsonl
M="$PY scripts/meta_dev.py --split $SP --log $L"
E="$PY scripts/preds_eval.py --split $SP --log $L"
part=${1:-all}
if [ $part = base ] || [ $part = all ]; then
  CUDA_VISIBLE_DEVICES=0 $M --variants C2 --save_preds C2r1 &
  CUDA_VISIBLE_DEVICES=1 $M --dump $R/dump_v3 --variants C3v3 --save_preds C3v3r1 &
  CUDA_VISIBLE_DEVICES=2 $M --variants base lin_bce lin_mse raw_mlp raw_lin &
  CUDA_VISIBLE_DEVICES=3 $M --target oi --variants C2 --save_preds C2oi &
  wait
  CUDA_VISIBLE_DEVICES=3 $M --dump $R/dump_v3 --target oi --variants C3v3 --save_preds C3v3oi
  $E --preds C2r1 C3v3r1; $E --preds C2oi C3v3oi --target oi
fi
if [ $part = wm ] || [ $part = all ]; then
  g=0; for v in ${VARIANTS:-small e3 frac25 steps5k}; do
    ( CUDA_VISIBLE_DEVICES=$g $M --variants C2 --target_dump $R/dump_robot_$v --target_proxy_dump $R/dump_proxy_$v --save_preds C2wm$v
      CUDA_VISIBLE_DEVICES=$g $M --dump $R/dump_v3 --variants C3v3 --target_dump $R/dump_v3_$v --save_preds C3v3wm$v
      $E --preds C2wm$v C3v3wm$v --dump $R/dump_robot_$v ) &
    g=$(( (g + 1) % 4 )); done; wait
fi
echo R1 META $part DONE $(date +%T)
