cd ~/cfrisk; R=/var/tmp/cfrisk
until [ $(ls $R/dump_v3/*_s[5-9]_*.npz 2>/dev/null | wc -l) -eq 120 ] && [ $(ls $R/dump_proxy/*_s[5-9].npz 2>/dev/null | wc -l) -eq 30 ]; do sleep 60; done; sleep 30
SPLIT=check scripts/r1_meta.sh base
ok() { for v in small e3 frac25 steps5k; do [ $(ls $R/dump_v3_$v/*_s[5-9]_*.npz 2>/dev/null | wc -l) -eq 120 ] || return 1; done; }
until ok; do sleep 60; done; sleep 30; SPLIT=check scripts/r1_meta.sh wm
