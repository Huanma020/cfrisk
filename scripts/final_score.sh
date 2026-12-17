#!/usr/bin/env bash
# PROTOCOL_FINAL scoring: members trained on dev seeds 0-9 of the other evaluation tasks (+ T's held-out proxy events
# for C2), predictions on seeds 20-29, then the frozen equal-weight stack and the report.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT=1; PY=~/.conda/envs/qcpu/bin/python; TR=0,1,2,3,4,5,6,7,8,9; TE=20,21,22,23,24,25,26,27,28,29
CUDA_VISIBLE_DEVICES=0 $PY scripts/meta_dev.py --variants extra --extra '{"proxy":"mix","nuis":1,"w_proxy":1.0,"loss":"bce"}' \
  --train_seeds $TR --test_seeds $TE --test_dump /var/tmp/cfrisk/dump_final --test_proxy_dump /var/tmp/cfrisk/dump_proxy_final --save_preds C2 &
CUDA_VISIBLE_DEVICES=1 $PY scripts/meta_dev.py --dump /var/tmp/cfrisk/dump_v3 --variants extra --extra '{"feats":"v1v3","ctx":1}' \
  --train_seeds $TR --test_seeds $TE --test_dump /var/tmp/cfrisk/dump_final_v3 --save_preds C3v3 &
wait
$PY scripts/final_report.py --preds C2 C3v3
