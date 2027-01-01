#!/usr/bin/env bash
# A104: one node's share of data/systems_img_enc2.json. Primary encoder MAE; the same frames also through SigLIP 2 and DINOv2-S.
# usage: S=/path/encmae enc2_node.sh "GPUS" K NN
set -u; cd ~/cfrisk; : ${S:?}; export IMGFILE=data/systems_img_enc2.json
ENC=mae_cls ENC2=siglipb_global,dinov2s_cls NOSTATE=1 S=$S bash scripts/aux/sysimg_spec_node.sh "$1" $2 $3 12 16 3
for e in siglipb_global dinov2s_cls; do S=${S}_$e TAG=_$e bash scripts/aux/sysimg_fit_base.sh "$1" 3; done
echo "$(date +%T) NODE DONE $(hostname -s)"
