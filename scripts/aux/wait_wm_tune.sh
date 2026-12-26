cd ~/cfrisk
ok() { for v in small e3 frac25 steps5k; do [ $(ls /var/tmp/cfrisk/dump_v3_$v/*_s[0-4]_*.npz 2>/dev/null | wc -l) -eq 120 ] || return 1; done; }
until ok; do sleep 60; done; sleep 30; SPLIT=tune scripts/r1_meta.sh wm
