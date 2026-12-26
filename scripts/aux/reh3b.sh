# A43 rehearsal of the addendum scripts on dev seed 9 (dirs *_reh); new-task path rehearsed with `can` as stand-in target
cd ~/cfrisk; V=/var/tmp/cfrisk
for p in "dump_robot dump_reh" "dump_v3 dump_reh_v3" "dump_robot dump_rehn" "dump_v3 dump_rehn_v3"; do set -- $p; mkdir -p $V/$2; cp $V/$1/*_s9_*.npz $V/$2/; done
for d in dump_proxy_reh dump_proxy_rehn; do mkdir -p $V/$d; cp $V/dump_proxy/*_s9.npz $V/$d/; done
DT=reh SEEDS=9 bash scripts/final3b_pipeline.sh; DT=reh SEEDS=9 PART=new TASKS=can bash scripts/final3b_pipeline.sh
DT=reh PT=final TR=0,1,2,3,4,5,6,7,8 TE=9 bash scripts/final3b_score.sh
DT=reh PT=final TR=0,1,2,3,4,5,6,7,8 TE=9 NT=can PART=new bash scripts/final3b_score.sh
