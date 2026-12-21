#!/usr/bin/env bash
# PROTOCOL_FINAL2 scoring on seeds 30-39. A: frozen MetaCFR-S (replication). B: zero-twin-label ZL-S. C: decision-aware.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT2=1; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk
TR=0,1,2,3,4,5,6,7,8,9; TE=30,31,32,33,34,35,36,37,38,39; M="$PY scripts/meta_dev.py --variants extra --test_seeds $TE"
# A: MetaCFR-S members exactly as PROTOCOL_FINAL (train seeds 0-9 of the other tasks; C2 adds T's proxies from 30-39)
CUDA_VISIBLE_DEVICES=0 $M --extra '{"proxy":"mix","nuis":1,"w_proxy":1.0,"loss":"bce"}' --train_seeds $TR \
  --test_dump $V/dump_final2 --test_proxy_dump $V/dump_proxy_final2 --save_preds C2 > logs/final2_A_C2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $M --dump $V/dump_v3 --extra '{"feats":"v1v3","ctx":1}' --train_seeds $TR \
  --test_dump $V/dump_final2_v3 --save_preds C3v3 > logs/final2_A_C3v3.log 2>&1 &
# B: zero-twin-label members (proxy events of T only; no twin outcome of any task enters training)
CUDA_VISIBLE_DEVICES=2 $M --extra '{"proxy":"only","nuis":1,"feats":"v1v3"}' --dump $V/dump_v3 --test_dump $V/dump_final2_v3 \
  --proxy_dump $V/dump_proxy_temp_v3_final2 --save_preds ZL_v1v3 > logs/final2_B_ZLv1v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $M --extra '{"proxy":"only","nuis":1}' --test_dump $V/dump_final2 \
  --proxy_dump $V/dump_proxy_final2 --test_proxy_dump $V/dump_proxy_temp_final2 --save_preds PXboth > logs/final2_B_PXboth.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $M --extra '{"proxy":"only","nuis":1,"width":256,"depth":3,"steps":10000,"cosine":1}' --test_dump $V/dump_final2 \
  --proxy_dump $V/dump_proxy_temp_final2 --save_preds PXtempwide > logs/final2_B_PXtempwide.log 2>&1 &
# C: decision-aware MetaCFR, trained on the dev decision dumps (seeds 0-4) of the other tasks
CUDA_VISIBLE_DEVICES=1 $M --dump $V/dump_dec --extra '{"feats":"v1v3dec","ctx":1}' --train_seeds 0,1,2,3,4 \
  --test_dump $V/dump_dec_final2 --save_preds DEC > logs/final2_C_DEC.log 2>&1 &
wait
$PY scripts/final_report.py --preds C2 C3v3 --pred_tag final2 --dump $V/dump_final2 --seeds $TE --out results/final2.jsonl | tee logs/final2_A_report.log
$PY scripts/final_report.py --preds ZL_v1v3 PXboth PXtempwide --pred_tag final2 --dump $V/dump_final2 --seeds $TE --out results/final2.jsonl | tee logs/final2_B_report.log
$PY scripts/final2_dec.py | tee logs/final2_C_report.log
