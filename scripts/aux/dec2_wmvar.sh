# A63: dump_dec2 for the four world-model variants of the target (dev seeds 0-4, six tasks; rn04).
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
for v in small e3 frac25 steps5k; do for s in 0 1 2 3 4; do for t in can lift liftpeg pokecube pullcube square; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 2; done
  CFRISK_WM_VARIANT=$v CFRISK_DUMP_V3=$R/dump_v3_$v CFRISK_DUMP_DEC2=$R/dump_dec2_$v CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/dec_dump2.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; done; wait; echo WMVAR DUMP DONE; for v in small e3 frac25 steps5k; do ls $R/dump_dec2_$v | wc -l; done
G=~/envs/cfrisk-gbdt/bin/python
for v in small e3 frac25 steps5k; do CUDA_VISIBLE_DEVICES=0 $G -u scripts/gain_final4.py --train_seeds 0,1,2,3,4 --test_dump $R/dump_dec2_$v --test_dumpx $R/dump_dec2x --seeds6 0,1,2,3,4 --seedsx 0,1,2,3,4 --mlp 0 --out results/gain_wmvar.jsonl > logs/gain_wmvar_$v.log 2>&1; done; echo WMVAR DONE
