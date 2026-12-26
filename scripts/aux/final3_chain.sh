# waits for the held-out-3 pipeline, then scores it once (run from the worktree at tag final-protocol-4)
cd ~/cfrisk_final3; until grep -q "FINAL3 PIPELINE DONE" logs/final3_pipeline.log; do sleep 120; done
bash scripts/final3_score.sh > logs/final3_score.log 2>&1
