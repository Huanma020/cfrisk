#!/usr/bin/env bash
# A89 step D helper: rn00's GPUs fit image systems until rn00 expires (2026-12-28 16:13). Pulls features from rn05, takes the
# systems from the end of the list (claims under logs/sysimg/claim), pushes the results back to rn05 after every system.
cd ~/cfrisk; S=/var/tmp/cfrisk/sysimg; R="srun --jobid=19849 --overlap -N1 -n1"; mkdir -p $S/feat $S/data logs/sysimg; touch -d 2000-01-01 $S/.pushed
. /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3; n=0
pull() { have=" $(ls $S/feat | tr '\n' ' ')"; $R bash -c "cd $S; for f in feat/img*.pt; do b=\$(basename \$f); case '$have' in *\" \$b \"*) ;; *) echo \$f; echo data/\${b%.pt}/meta.npz;; esac; done | tar cf - -T -" 2>/dev/null | tar xf - -C $S; }
push() { ( flock 8; cd $S; touch .pushing; { find ab_feat ab_phys -name "img*.npz" -newer .pushed; find fits -maxdepth 2 \( -name fits.pt -o -name readout.pt \) -newer .pushed; } 2>/dev/null > .list; [ -s .list ] && tar cf - -T .list | $R tar xf - -C $S && mv .pushing .pushed && echo "$(date +%T) pushed $(grep -c ab_phys .list) systems" ) 8> $S/.pushlock; }
ids=$(~/envs/cfrisk-gbdt/bin/python -c "import json;print(' '.join(s['id'] for s in json.load(open('data/systems_img.json'))[::-1]))")
while [ $(date +%H%M) -lt 1535 ]; do pull; left=0
  for i in $ids; do [ -f $S/feat/$i.pt ] || continue; [ -d logs/sysimg/claim/$i ] && continue; [ $(date +%H%M) -ge 1535 ] && break; left=1
    while [ $(jobs -rp | wc -l) -ge ${PAR:-8} ]; do sleep 5; done
    ( CUDA_VISIBLE_DEVICES=$(( n % 4 )) python scripts/sysimg_ab.py $i > logs/sysimg/ab_$i.log 2>&1 && echo "$(date +%T) done $i (rn00)" || echo "$(date +%T) FAILED ab $i (rn00)"; push ) & n=$((n+1)); sleep 2
  done; [ $left = 0 ] && [ $(ls logs/sysimg/claim | wc -l) -ge 48 ] && break; sleep 60
done; wait; push; echo "$(date +%T) RN00 WORKER DONE"
