# Held-out-3 orchestration on rn04 (not part of the tagged code): A-D from ~/cfrisk_final3 (tag final-protocol-4),
# F-H from ~/cfrisk_final3b (tag final-protocol-5). Each scoring script runs exactly once.
A=~/cfrisk_final3; B=~/cfrisk_final3b; M=~/cfrisk
until grep -q "H3 DATA DONE" $M/logs/h3_main.log 2>/dev/null; do sleep 120; done
( cd $M && bash scripts/heldout3_data.sh > logs/h3_repair.log 2>&1 )          # resumable: fills any query file that failed (A39)
until grep -q "FINAL3 PIPELINE DONE" $A/logs/final3_pipeline.log; do sleep 120; done
( cd $A && bash scripts/final3_score.sh > logs/final3_score.log 2>&1 )
( cd $B && bash scripts/final3b_pipeline.sh > logs/final3b_pipeline.log 2>&1 && bash scripts/final3b_score.sh > logs/final3b_score.log 2>&1 )
echo ORCH SIX DONE $(date +%T)
until grep -q "H3N DATA DONE" $M/logs/h3n_main.log 2>/dev/null; do sleep 120; done
( cd $M && bash scripts/heldout3_newtask_data.sh > logs/h3n_repair.log 2>&1 )
( cd $A && bash scripts/final3_newtask_pipeline.sh > logs/final3n_pipeline.log 2>&1 && bash scripts/final3_score_E.sh > logs/final3_score_E.log 2>&1 )
( cd $B && PART=new bash scripts/final3b_pipeline.sh > logs/final3bn_pipeline.log 2>&1 && PART=new bash scripts/final3b_score.sh > logs/final3bn_score.log 2>&1 )
echo ORCH NEW DONE $(date +%T)
