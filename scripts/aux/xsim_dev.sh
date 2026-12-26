# A39: cross-simulator transfer on dev seeds. SPLIT=tune|check
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; SP=${SPLIT:-tune}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9); M="$PY scripts/meta_dev.py --split $SP --log results/xsim_meta.jsonl"
RM=lift,can,square; MS=pullcube,pokecube,liftpeg
CUDA_VISIBLE_DEVICES=0 $M --variants C2 --train_tasks $RM --save_preds C2xs &
CUDA_VISIBLE_DEVICES=1 $M --variants C2 --train_tasks $MS --save_preds C2xs &
CUDA_VISIBLE_DEVICES=2 $M --dump $R/dump_v3 --variants C3v3 --train_tasks $RM --save_preds C3v3xs &
CUDA_VISIBLE_DEVICES=3 $M --dump $R/dump_v3 --variants C3v3 --train_tasks $MS --save_preds C3v3xs &
wait
CUDA_VISIBLE_DEVICES=0 $M --variants base --train_tasks $RM --save_preds Bbasexs &
CUDA_VISIBLE_DEVICES=1 $M --variants base --train_tasks $MS --save_preds Bbasexs &
wait
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/xsim_compare.jsonl"
$C --preds C2xs C3v3xs --vs C2r1 --name xsim_MetaCFR-S
$C --preds Bbasexs --name xsim_base
echo XSIM $SP DONE
