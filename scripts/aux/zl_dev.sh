# A41: zero-twin-label members on dev seeds (configs frozen in PROTOCOL_FINAL2) and combinations. SPLIT=tune|check
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk; SP=${SPLIT:-tune}
SEEDS=$([ $SP = tune ] && echo 0,1,2,3,4 || echo 5,6,7,8,9); M="$PY scripts/meta_dev.py --split $SP --log results/zl_meta.jsonl"
until grep -q "PTEMP DONE" logs/ptemp_main.log; do sleep 10; done
CUDA_VISIBLE_DEVICES=0 $M --variants extra --extra '{"proxy":"only","nuis":1,"feats":"v1v3"}' --dump $V/dump_v3 --proxy_dump $V/dump_proxy_temp_v3 --save_preds ZL_v1v3 &
CUDA_VISIBLE_DEVICES=1 $M --variants extra --extra '{"proxy":"only","nuis":1}' --proxy_dump $V/dump_proxy --test_proxy_dump $V/dump_proxy_temp --save_preds PXboth &
CUDA_VISIBLE_DEVICES=2 $M --variants extra --extra '{"proxy":"only","nuis":1,"width":256,"depth":3,"steps":10000,"cosine":1}' --proxy_dump $V/dump_proxy_temp --save_preds PXtempwide &
wait
C="$PY scripts/compare_report.py --tag $SP --seeds $SEEDS --out results/zl_compare.jsonl"
Z="ZL_v1v3 PXboth PXtempwide"
$C --preds $Z --name ZL
$C --preds C2r1 C3v3r1 $Z --vs C2r1 --name LOTO+ZL
$C --preds C3v3r1 $Z --name C+ZL
[ $SP = tune ] && { $C --preds C2xs C3v3xs $Z --name XSIM+ZL; $C --preds C3v3xs $Z --name XSIMC+ZL; }
echo ZL $SP DONE
