#!/usr/bin/env bash
# PROTOCOL_FINAL4 scoring (run once, after final4_pipeline.sh).
#   PART=gain  K1-K4, gain correction on eleven tasks (scripts/gain_final4.py)
#   PART=rank  old main line on the six evaluation tasks, seeds 50-59: MetaCFR-S (criterion A), xgb_rank on base
#              features (opponent fixed on dev seeds), XGBoost on our inputs
# DT / PT / TR / TE are overridden only in the dev rehearsal.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT4=1; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; V=/var/tmp/cfrisk
DT=${DT:-final4}; PT=${PT:-final4}; TR=${TR:-0,1,2,3,4,5,6,7,8,9}; TE=${TE:-50,51,52,53,54,55,56,57,58,59}; mkdir -p logs/final4
if [ "${PART:-gain}" = gain ]; then
  $G scripts/gain_final4.py --test_dump $V/dump_dec2_$DT 2>&1 | grep -v 'Warn\|Falling\|Potential\|^- \|^$\|This warning\|return func' | tee logs/final4/report_gain.log
else
  D=$V/dump_$DT; D3=$V/dump_${DT}_v3; PXN=$V/dump_proxy_$DT; E=$V/export_$DT
  M="$PY scripts/meta_dev.py --train_seeds $TR --test_seeds $TE --log results/final4_meta.jsonl"
  C="$PY scripts/compare_report.py --tag $PT --seeds $TE --out results/final4_compare.jsonl --dump $D"
  CUDA_VISIBLE_DEVICES=0 $M --variants C2 --test_dump $D --test_proxy_dump $PXN --save_preds C2 > logs/final4/rank_C2.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $M --dump $V/dump_v3 --variants C3v3 --test_dump $D3 --save_preds C3v3 > logs/final4/rank_C3v3.log 2>&1 &
  ( CUDA_VISIBLE_DEVICES=2 $M --export $E --variants base C2 --test_dump $D --test_proxy_dump $PXN
    CUDA_VISIBLE_DEVICES=2 $M --export $E --dump $V/dump_v3 --variants C3v3 --test_dump $D3 ) > logs/final4/rank_export.log 2>&1 &
  wait
  CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $E --variant base --tag $PT --log results/final4_gbdt.jsonl --models xgb_rank xgb_reg xgb_cls > logs/final4/rank_g_a.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $G scripts/gbdt_baseline.py --export $E --variant C2 --tag $PT --sfx _P --log results/final4_gbdt.jsonl --models xgb_cls > logs/final4/rank_g_b.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $G scripts/gbdt_baseline.py --export $E --variant C3v3 --tag $PT --sfx _C --log results/final4_gbdt.jsonl --models xgb_reg > logs/final4/rank_g_c.log 2>&1 &
  wait
  { $C --preds C2 C3v3 --vs Gxgb_rank Gxgb_reg Gxgb_cls Gxgb_reg_C --name R_MetaCFR-S
    $C --preds Gxgb_rank --name R_xgb_rank_base
    $C --preds Gxgb_cls_P Gxgb_reg_C --vs Gxgb_rank --name R_xgb_on_our_inputs
    $C --preds Gxgb_reg_C --vs Gxgb_rank --name R_xgb_on_MetaCFR-C_inputs
  } 2>&1 | tee logs/final4/report_rank.log
fi
echo FINAL4 SCORE ${PART:-gain} DONE $(date +%T)
