# A65: proxy-calibration dumps. usage: pcal_run.sh "<tasks>"
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
for s in 0 1 2 3 4 5 6 7 8 9; do for t in $1; do
  while [ $(jobs -rp | wc -l) -ge 8 ]; do sleep 1; done
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=2 $PY scripts/gain_pcal_dump.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; wait; echo PCAL DONE; ls /var/tmp/cfrisk/dump_pcal | wc -l
