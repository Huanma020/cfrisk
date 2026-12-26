# A48: v4 features on dev seeds. SPLIT=tune|check
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; V=/var/tmp/cfrisk; SP=${SPLIT:-tune}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9)
M="$PY scripts/meta_dev.py --split $SP --log results/v4_meta.jsonl --dump $V/dump_v4"
CUDA_VISIBLE_DEVICES=0 $M --variants C3v4 --save_preds C3v4 &
CUDA_VISIBLE_DEVICES=1 $M --variants C3ctx2 --save_preds C3ctx2 &
CUDA_VISIBLE_DEVICES=2 $M --variants basev4 --save_preds basev4 &
CUDA_VISIBLE_DEVICES=3 $M --variants C3v4 --export $V/export_v4_$SP &
wait
CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $V/export_v4_$SP --variant C3v4 --tag $SP --sfx _Cv4 --models xgb_reg
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/v4_compare.jsonl --dump $V/dump_v4"
$C --preds C3v4 --vs C3v3r1 C3ctx2 Gxgb_rank --name C3v4
$C --preds basev4 --vs Bbase --name basev4
$C --preds Gxgb_reg_Cv4 --vs Gxgb_reg_C Gxgb_rank --name xgb_Cv4
$C --preds C2r1 C3v4 --vs Gxgb_rank --name C2+C3v4
echo V4EVAL $SP DONE
