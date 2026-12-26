#!/usr/bin/env bash
# Runs on rn04: after the held-out-3 data are generated, build the actuation-noise dev data (A35).
cd "$(dirname "$0")/.."
until grep -q "H3 DATA DONE" logs/h3_main.log 2>/dev/null; do sleep 60; done
scripts/noise_pipeline.sh > logs/an_main.log 2>&1; echo CHAIN R2 DONE $(date +%T)
