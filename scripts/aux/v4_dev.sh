cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; i=0
for s in ${SEEDS:-0 1 2 3 4 5 6 7 8 9}; do for t in lift can square pullcube pokecube liftpeg; do
  while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 3; done; g=$((i % 4)); i=$((i+1))
  [ -f /var/tmp/cfrisk/dump_v4/${t}_s${s}_flip.npz ] || CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 $PY scripts/feat_v4.py --task $t --seed $s > logs/v4_${t}_s$s.log 2>&1 &
done; done; wait; echo V4 DONE
