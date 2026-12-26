# A40: tree baselines on dev seeds. SPLIT=tune|check
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; R=/var/tmp/cfrisk; SP=${SPLIT:-tune}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9); E=$R/export_$SP; M="$PY scripts/meta_dev.py --split $SP --log results/gbdt_export.jsonl --export $E"
CUDA_VISIBLE_DEVICES=0 $M --variants base C2 & CUDA_VISIBLE_DEVICES=1 $M --dump $R/dump_v3 --variants C3v3 & wait
CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $E --variant base --tag $SP --models xgb_reg xgb_cls xgb_rank cat_reg &
CUDA_VISIBLE_DEVICES=1 $G scripts/gbdt_baseline.py --export $E --variant base --tag $SP --models lgbm_reg rf --gpu 0 &
CUDA_VISIBLE_DEVICES=2 $G scripts/gbdt_baseline.py --export $E --variant C2 --tag $SP --sfx _P --models xgb_cls &
CUDA_VISIBLE_DEVICES=3 $G scripts/gbdt_baseline.py --export $E --variant C3v3 --tag $SP --sfx _C --models xgb_reg &
wait
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/gbdt_compare.jsonl"
for m in xgb_reg xgb_cls xgb_rank cat_reg lgbm_reg rf; do $C --preds G$m --name G$m; done
$C --preds Gxgb_cls_P Gxgb_reg_C --name MetaCFR-S-trees
$C --preds C2r1 C3v3r1 --vs Gxgb_reg Gxgb_cls Gxgb_rank Gcat_reg Glgbm_reg Grf Gxgb_cls_P Gxgb_reg_C --name MetaCFR-S
echo GBDT $SP DONE
