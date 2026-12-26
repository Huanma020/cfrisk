#!/usr/bin/env bash
# PROTOCOL_FINAL3 E scoring: MetaCFR-S trained on dev seeds 0-9 of all six evaluation tasks, applied to the five new
# target tasks (seeds 40-44). Report: results/final3_compare.jsonl (name E_newtasks).
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk
TR=0,1,2,3,4,5,6,7,8,9; TE=40,41,42,43,44; NT=tool_hang,pickcube,pushcube,stackcube,rollball
M="$PY scripts/meta_dev.py --train_seeds $TR --test_seeds $TE --new_targets $NT --log results/final3_meta.jsonl"
CUDA_VISIBLE_DEVICES=0 $M --variants C2 --test_dump $V/dump_final3n --test_proxy_dump $V/dump_proxy_final3n --save_preds C2n > logs/final3E_C2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $M --dump $V/dump_v3 --variants C3v3 --test_dump $V/dump_final3n_v3 --save_preds C3v3n > logs/final3E_C3v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $M --variants base --test_dump $V/dump_final3n --save_preds Bbasen > logs/final3E_base.log 2>&1 &
wait
$PY scripts/compare_report.py --tag final3 --seeds $TE --tasks $NT --dump $V/dump_final3n --preds C2n C3v3n --vs Bbasen \
  --out results/final3_compare.jsonl --name E_newtasks | tee logs/final3_report_E.log
