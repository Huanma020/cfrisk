# usage: gain_nn_run.sh "<tasks>"   (dev seeds 0-9)
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
for s in 0 1 2 3 4 5 6 7 8 9; do for t in $1; do
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 2; done
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=4 $PY scripts/gain_nn.py --task $t --seed $s 2>&1 | tail -1 & i=$((i+1))
done; done; wait; echo NN DONE; ls /var/tmp/cfrisk/dump_nn | wc -l
