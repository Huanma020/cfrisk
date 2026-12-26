# A47: zero-label scores as input features of the cross-system detector. SPLIT=tune|check
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; V=/var/tmp/cfrisk; SP=${SPLIT:-tune}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9); Z=ZL_v1v3,PXboth,PXtempwide
M="$PY scripts/meta_dev.py --split $SP --log results/zlfeat_meta.jsonl --dump $V/dump_v3 --zl_feats $Z"
CUDA_VISIBLE_DEVICES=0 $M --variants C3zl --save_preds C3zl &
CUDA_VISIBLE_DEVICES=1 $M --variants C3zl --train_tasks lift,can,square --save_preds C3zlxs &
CUDA_VISIBLE_DEVICES=2 $M --variants C3zl --train_tasks pullcube,pokecube,liftpeg --save_preds C3zlxs &
CUDA_VISIBLE_DEVICES=3 $M --variants C3zl --export $V/export_zl_$SP &
wait
CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $V/export_zl_$SP --variant C3zl --tag $SP --sfx _Czl --models xgb_reg
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/zlfeat_compare.jsonl"
$C --preds C3zl --vs C3v3r1 Gxgb_rank --name C3zl
$C --preds C2r1 C3zl --vs Gxgb_rank --name C2+C3zl
$C --preds Gxgb_reg_Czl --vs Gxgb_reg_C Gxgb_rank --name xgb_Czl
$C --preds C3zl Gxgb_reg_Czl --vs Gxgb_rank --name C3zl+xgb_Czl
$C --preds C3zlxs --name C3zl_XSIM
echo ZLFEAT $SP DONE
