#!/usr/bin/env bash
# Runs on rn04: after the held-out-3 data: new-task held-out data (A36), then the actuation-noise dev data (A35).
cd "$(dirname "$0")/.."
~/envs/cfrisk-sim/bin/python scripts/fetch_assets.py > logs/fetch_assets_r2.log 2>&1
until grep -q "H3 DATA DONE" logs/h3_main.log 2>/dev/null; do sleep 60; done
scripts/heldout3_newtask_data.sh > logs/h3n_main.log 2>&1
scripts/noise_pipeline.sh > logs/an_main.log 2>&1; echo CHAIN R2 DONE $(date +%T)
