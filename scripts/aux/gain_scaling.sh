cd ~/cfrisk; G=~/envs/cfrisk-gbdt/bin/python
CUDA_VISIBLE_DEVICES=0 $G -u scripts/gain_scaling.py --targets can lift liftpeg > logs/gain_scaling_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $G -u scripts/gain_scaling.py --targets pokecube pullcube square > logs/gain_scaling_1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $G -u scripts/gain_scaling.py --targets tool_hang pickcube pushcube > logs/gain_scaling_2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $G -u scripts/gain_scaling.py --targets stackcube rollball > logs/gain_scaling_3.log 2>&1 & wait; echo SCALING DONE
