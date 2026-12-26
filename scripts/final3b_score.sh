#!/usr/bin/env bash
# PROTOCOL_FINAL3 addendum scoring (run once, after final3_score.sh and final3b_pipeline.sh):
#   F cross-simulator transfer, G zero-label members on the six tasks, H tree-ensemble baselines   (PART=six)
#   G' zero-label members on the five new tasks                                                      (PART=new)
# TR/TE/DT/PT/NT are overridden only in the dev rehearsal.
cd "$(dirname "$0")/.."; export CFRISK_HELDOUT3=1; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; V=/var/tmp/cfrisk
DT=${DT:-final3}; PT=${PT:-final3}; TR=${TR:-0,1,2,3,4,5,6,7,8,9}; O=results/final3b_compare.jsonl
ZL1='{"proxy":"only","nuis":1,"feats":"v1v3"}'; ZL2='{"proxy":"only","nuis":1}'; ZL3='{"proxy":"only","nuis":1,"width":256,"depth":3,"steps":10000,"cosine":1}'
if [ "${PART:-six}" = six ]; then
  TE=${TE:-40,41,42,43,44,45,46,47,48,49}; D=$V/dump_$DT; D3=$V/dump_${DT}_v3; PXN=$V/dump_proxy_$DT; PXT=$V/dump_proxy_temp_$DT; PXT3=$V/dump_proxy_temp_v3_$DT
  M="$PY scripts/meta_dev.py --train_seeds $TR --test_seeds $TE --log results/final3b_meta.jsonl"
  C="$PY scripts/compare_report.py --tag $PT --seeds $TE --out $O --dump $D"
  RM=lift,can,square; MS=pullcube,pokecube,liftpeg
  # F: twin-labelled sources from the other simulator only
  CUDA_VISIBLE_DEVICES=0 $M --variants C2 --train_tasks $RM --test_dump $D --test_proxy_dump $PXN --save_preds C2xs > logs/final3b_F_C2_rm.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $M --variants C2 --train_tasks $MS --test_dump $D --test_proxy_dump $PXN --save_preds C2xs > logs/final3b_F_C2_ms.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $M --dump $V/dump_v3 --variants C3v3 --train_tasks $RM --test_dump $D3 --save_preds C3v3xs > logs/final3b_F_C3_rm.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $M --dump $V/dump_v3 --variants C3v3 --train_tasks $MS --test_dump $D3 --save_preds C3v3xs > logs/final3b_F_C3_ms.log 2>&1 &
  wait
  # G: zero-twin-label members (proxy events of the target only)
  CUDA_VISIBLE_DEVICES=0 $M --variants extra --extra "$ZL1" --dump $V/dump_v3 --test_dump $D3 --proxy_dump $PXT3 --save_preds ZL_v1v3 > logs/final3b_G_ZL1.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $M --variants extra --extra "$ZL2" --test_dump $D --proxy_dump $PXN --test_proxy_dump $PXT --save_preds PXboth > logs/final3b_G_ZL2.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $M --variants extra --extra "$ZL3" --test_dump $D --proxy_dump $PXT --save_preds PXtempwide > logs/final3b_G_ZL3.log 2>&1 &
  # H: tree ensembles on the exported arrays
  E=$V/export_$DT
  ( CUDA_VISIBLE_DEVICES=3 $M --export $E --variants base C2 --test_dump $D --test_proxy_dump $PXN
    CUDA_VISIBLE_DEVICES=3 $M --export $E --dump $V/dump_v3 --variants C3v3 --test_dump $D3 ) > logs/final3b_H_export.log 2>&1 &
  wait
  CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $E --variant base --tag $PT --log results/final3b_gbdt.jsonl --models xgb_reg xgb_cls xgb_rank cat_reg > logs/final3b_H_a.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $G scripts/gbdt_baseline.py --export $E --variant base --tag $PT --log results/final3b_gbdt.jsonl --models lgbm_reg rf --gpu 0 > logs/final3b_H_b.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $G scripts/gbdt_baseline.py --export $E --variant C2 --tag $PT --sfx _P --log results/final3b_gbdt.jsonl --models xgb_cls > logs/final3b_H_c.log 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $G scripts/gbdt_baseline.py --export $E --variant C3v3 --tag $PT --sfx _C --log results/final3b_gbdt.jsonl --models xgb_reg > logs/final3b_H_d.log 2>&1 &
  wait
  { $C --preds C2xs C3v3xs --name F_xsim
    $C --preds ZL_v1v3 PXboth PXtempwide --name G_ZL
    $C --preds C2xs C3v3xs ZL_v1v3 PXboth PXtempwide --name F_xsim+ZL
    for m in xgb_reg xgb_cls xgb_rank cat_reg lgbm_reg rf; do $C --preds G$m --name H_$m; done
    $C --preds Gxgb_cls_P Gxgb_reg_C --name H_MetaCFR-S-trees
    [ -d $V/preds/C2_$PT ] && $C --preds C2 C3v3 --vs Gxgb_reg Gxgb_cls Gxgb_rank Gcat_reg Glgbm_reg Grf Gxgb_reg_C --name H_MetaCFR-S_vs_trees
  } 2>&1 | tee logs/final3b_report_six.log
else
  TE=${TE:-40,41,42,43,44}; NT=${NT:-tool_hang,pickcube,pushcube,stackcube,rollball}
  D=$V/dump_${DT}n; D3=$V/dump_${DT}n_v3; PXN=$V/dump_proxy_${DT}n; PXT=$V/dump_proxy_temp_${DT}n; PXT3=$V/dump_proxy_temp_v3_${DT}n
  M="$PY scripts/meta_dev.py --train_seeds $TR --test_seeds $TE --new_targets $NT --log results/final3b_meta.jsonl"
  CUDA_VISIBLE_DEVICES=0 $M --variants extra --extra "$ZL1" --dump $V/dump_v3 --test_dump $D3 --proxy_dump $PXT3 --save_preds ZL_v1v3n > logs/final3b_Gn_ZL1.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 $M --variants extra --extra "$ZL2" --test_dump $D --proxy_dump $PXN --test_proxy_dump $PXT --save_preds PXbothn > logs/final3b_Gn_ZL2.log 2>&1 &
  CUDA_VISIBLE_DEVICES=2 $M --variants extra --extra "$ZL3" --test_dump $D --proxy_dump $PXT --save_preds PXtempwiden > logs/final3b_Gn_ZL3.log 2>&1 &
  wait
  $PY scripts/compare_report.py --tag $PT --seeds $TE --tasks $NT --dump $D --out $O --preds ZL_v1v3n PXbothn PXtempwiden --name Gn_ZL_newtasks 2>&1 | tee logs/final3b_report_new.log
fi
echo FINAL3B SCORE ${PART:-six} DONE $(date +%T)
