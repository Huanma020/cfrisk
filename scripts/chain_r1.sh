#!/usr/bin/env bash
# Runs on rn04: after dev seeds 0-4 are rebuilt, rebuild check seeds 5-9 (+ WM variants), then held-out-3 data.
cd "$(dirname "$0")/.."
until grep -q "REGEN DONE" logs/regen_main_s0-4.log; do sleep 60; done
SEEDS="5 6 7 8 9" scripts/regen_pipeline2.sh > logs/regen_main_s5-9.log 2>&1 &
NPAR=2 SEEDS="5 6 7 8 9" scripts/wmvar_pipeline.sh > logs/wmvar_main_s5-9.log 2>&1 &
sleep 60; until tail -n1 logs/regen_collect_5_6_7_8_9.log 2>/dev/null | grep -q "COLLECT DONE"; do sleep 60; done
scripts/heldout3_data.sh > logs/h3_main.log 2>&1
wait; echo CHAIN R1 DONE $(date +%T)
