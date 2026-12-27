cd ~/cfrisk; P="$HOME/envs/cfrisk-sim/bin/python -u scripts/ppo_train.py"
CUDA_VISIBLE_DEVICES=0 $P --env PlaceSphere-v1 --steps 30000000 > logs/ppo_PlaceSphere.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $P --env PullCubeTool-v1 --steps 50000000 --ep_len 100 > logs/ppo_PullCubeTool.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P --env PegInsertionSide-v1 --steps 60000000 --ep_len 100 > logs/ppo_PegInsertionSide.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $P --env StackPyramid-v1 --steps 60000000 --ep_len 100 > logs/ppo_StackPyramid.log 2>&1 & wait; echo PPO DONE $(date +%T)
