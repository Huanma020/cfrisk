# A60: dump_dec2 on the actuation-noise dev data (rn00), seeds 0-4, six tasks.
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; R=/var/tmp/cfrisk; i=0
export CFRISK_ACT_NOISE=0.2 CFRISK_DATA=$R/data_an CFRISK_QDIR=$R/queries_an CFRISK_DUMP_V3=$R/dump_v3_an CFRISK_DUMP_DEC2=$R/dump_dec2_an
for s in 0 1 2 3 4; do for t in can lift liftpeg pokecube pullcube square; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/dec_dump2.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; wait; echo DEC2 NOISE DONE; ls $R/dump_dec2_an | wc -l; mkdir -p ~/cfrisk_data/an; cp -r $R/dump_dec2_an ~/cfrisk_data/an/
