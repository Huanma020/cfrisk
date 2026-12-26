#!/usr/bin/env bash
# PROTOCOL_FINAL3 scoring on seeds 40-49 (run once, after final3_pipeline.sh). Members train on dev seeds 0-9 of the
# other five tasks; no twin outcome of seeds 40-49 enters training. Report: results/final3_compare.jsonl
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk
TR=${TR:-0,1,2,3,4,5,6,7,8,9}; TE=${TE:-40,41,42,43,44,45,46,47,48,49}   # overridden only in the dev rehearsal (A38)
M="$PY scripts/meta_dev.py --train_seeds $TR --test_seeds $TE --log results/final3_meta.jsonl"
C="$PY scripts/compare_report.py --tag final3 --seeds $TE --out results/final3_compare.jsonl"
# A + B: MetaCFR-S (frozen members) and the five learned baselines
CUDA_VISIBLE_DEVICES=0 $M --variants C2 --test_dump $V/dump_final3 --test_proxy_dump $V/dump_proxy_final3 --save_preds C2 > logs/final3_C2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $M --dump $V/dump_v3 --variants C3v3 --test_dump $V/dump_final3_v3 --save_preds C3v3 > logs/final3_C3v3.log 2>&1 &
( for b in base lin_bce lin_mse; do CUDA_VISIBLE_DEVICES=2 $M --variants $b --test_dump $V/dump_final3 --save_preds B$b; done ) > logs/final3_B1.log 2>&1 &
( for b in raw_mlp raw_lin; do CUDA_VISIBLE_DEVICES=3 $M --variants $b --test_dump $V/dump_final3 --save_preds B$b; done ) > logs/final3_B2.log 2>&1 &
wait
# C: errors of the model prediction T_O
CUDA_VISIBLE_DEVICES=0 $M --target oi --variants C2 --test_dump $V/dump_final3 --test_proxy_dump $V/dump_proxy_final3 --save_preds C2oi > logs/final3_C2oi.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $M --target oi --dump $V/dump_v3 --variants C3v3 --test_dump $V/dump_final3_v3 --save_preds C3v3oi > logs/final3_C3v3oi.log 2>&1 &
# D: target world-model variants (training tasks keep the default world model)
g=2; for v in small e3 frac25 steps5k; do
  ( CUDA_VISIBLE_DEVICES=$g $M --variants C2 --target_dump $V/dump_final3_$v --target_proxy_dump $V/dump_proxy_final3_$v --save_preds C2wm$v
    CUDA_VISIBLE_DEVICES=$g $M --dump $V/dump_v3 --variants C3v3 --target_dump $V/dump_final3_v3_$v --save_preds C3v3wm$v ) > logs/final3_wm_$v.log 2>&1 &
  g=$(( g == 3 ? 2 : 3 )); done
wait
$C --dump $V/dump_final3 --preds C2 C3v3 --vs Bbase Blin_bce Blin_mse Braw_mlp Braw_lin --name A_B_MetaCFR-S | tee logs/final3_report_AB.log
$C --dump $V/dump_final3 --preds C2oi C3v3oi --target oi --name C_TO | tee logs/final3_report_C.log
for v in small e3 frac25 steps5k; do $C --dump $V/dump_final3_$v --preds C2wm$v C3v3wm$v --name D_wm_$v; done | tee logs/final3_report_D.log
echo FINAL3 SCORE DONE $(date +%T)
