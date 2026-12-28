#!/usr/bin/env bash
# A89: run cwm_measure.sh for every listed dataset as soon as it is ready; exits when all are in results/cwm_ab.jsonl.
cd ~/cfrisk; while :; do todo=(); for d in "$@"; do grep -q "\"dataset\": \"$d\"" results/cwm_ab.jsonl 2>/dev/null || todo+=($d); done
  [ ${#todo[@]} -eq 0 ] && break; bash scripts/aux/cwm_measure.sh "${todo[@]}" 2>&1 | grep -v "^not ready" | cut -c1-900 | sed "s/^/$(date +%T) /"; sleep 45; done; echo "$(date +%T) ALL MEASURED: $*"
