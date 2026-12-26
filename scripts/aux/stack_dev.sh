# A42: proxy-validated transfer on dev seeds. SPLIT=tune|check ; VAR=stack
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk; SP=${SPLIT:-tune}; VAR=${VAR:-stack}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9)
M="$PY scripts/meta_dev.py --split $SP --log results/stack_meta.jsonl --dump $V/dump_v3 --proxy_dump $V/dump_proxy_temp_v3 --variants $VAR"
CUDA_VISIBLE_DEVICES=0 $M --save_preds ${VAR}L &
CUDA_VISIBLE_DEVICES=1 $M --train_tasks lift,can,square --save_preds ${VAR}X &
CUDA_VISIBLE_DEVICES=2 $M --train_tasks pullcube,pokecube,liftpeg --save_preds ${VAR}X &
wait
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/stack_compare.jsonl"
$C --preds ${VAR}L --vs C3v3r1 --name ${VAR}_LOTO
$C --preds ${VAR}X --name ${VAR}_XSIM
echo STACK $SP $VAR DONE
