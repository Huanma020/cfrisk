# A41: temporal proxy events (and their v3 version) for dev seeds 0-9, needed by the zero-label members
cd ~/cfrisk; PY=~/.conda/envs/qcpu/bin/python; V=/var/tmp/cfrisk; i=0
for s in 0 1 2 3 4 5 6 7 8 9; do for t in lift can square pullcube pokecube liftpeg; do
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 5; done; g=$((i % 4)); i=$((i+1))
  ( export CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 CFRISK_PROXY_MODE=temporal CFRISK_PROXY_LOG=results/proxy_temp_dev.jsonl
    [ -f $V/dump_proxy_temp/${t}_s$s.npz ] || CFRISK_PROXY_DUMP=$V/dump_proxy_temp $PY scripts/proxy_dump.py --task $t --seed $s > logs/ptemp_${t}_s$s.log 2>&1
    [ -f $V/dump_proxy_temp_v3/${t}_s$s.npz ] || CFRISK_PROXY_V3=1 CFRISK_PROXY_DUMP=$V/dump_proxy_temp_v3 $PY scripts/proxy_dump.py --task $t --seed $s >> logs/ptemp_${t}_s$s.log 2>&1
    echo "done $t s$s $(date +%T)" ) &
done; done; wait; echo PTEMP DONE $(date +%T)
