#!/usr/bin/env bash
# rn04: after the held-out-3 data, new-task held-out data (A36). (The noise data now run on rn00, A37.)
cd "$(dirname "$0")/.."
until grep -q "H3 DATA DONE" logs/h3_main.log 2>/dev/null; do sleep 60; done
scripts/heldout3_newtask_data.sh > logs/h3n_main.log 2>&1; echo CHAIN R2C DONE $(date +%T)
