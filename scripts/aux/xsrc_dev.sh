# A53: more source tasks (five extra tasks' dev seeds 0-4 added as sources). SPLIT=tune only (extra tasks have seeds 0-4).
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; G=~/envs/cfrisk-gbdt/bin/python; R=/var/tmp/cfrisk; SP=tune; SEEDS=0,1,2,3,4; E=$R/export_x_$SP
for d in dump_robot dump_v3 dump_proxy; do cp -n ~/cfrisk_data/extra_dev/$d/* $R/$d/; done
M="$PY scripts/meta_dev.py --split $SP --log results/xsrc_dev.jsonl"
CUDA_VISIBLE_DEVICES=0 $M --variants C2x --save_preds C2xr1 > logs/xsrc_meta_a.log 2>&1 & CUDA_VISIBLE_DEVICES=1 $M --dump $R/dump_v3 --variants C3v3x --save_preds C3v3xr1 > logs/xsrc_meta_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $M --export $E --variants basex C2x > logs/xsrc_exp_a.log 2>&1 & CUDA_VISIBLE_DEVICES=3 $M --export $E --dump $R/dump_v3 --variants C3v3x > logs/xsrc_exp_b.log 2>&1 & wait
CUDA_VISIBLE_DEVICES=0 $G scripts/gbdt_baseline.py --export $E --variant basex --tag $SP --sfx _X --models xgb_reg xgb_cls xgb_rank > logs/xsrc_g_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $G scripts/gbdt_baseline.py --export $E --variant C2x --tag $SP --sfx _PX --models xgb_cls > logs/xsrc_g_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $G scripts/gbdt_baseline.py --export $E --variant C3v3x --tag $SP --sfx _CX --models xgb_reg > logs/xsrc_g_c.log 2>&1 & wait
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/xsrc_compare.jsonl"
ls $R/preds | grep -i "x" | head -20
$C --preds C2xr1 C3v3xr1 --vs C2r1 C3v3r1 Gxgb_rank Gxgb_rank_X --name MetaCFR-S-x
$C --preds Gxgb_rank_X --vs Gxgb_rank --name xgb_rank_x
$C --preds C2xr1 C3v3xr1 Gxgb_cls_PX Gxgb_reg_CX --vs Gxgb_rank Gxgb_rank_X --name ens4x
echo XSRC DONE
