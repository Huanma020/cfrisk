#!/usr/bin/env bash
# A89 step D: encode every rendered image system that has no features yet, on the given GPUs in parallel (disjoint halves).
cd ~/cfrisk; . /var/tmp/cfrisk/cwm/venv/bin/activate; export HF_HOME=/var/tmp/cfrisk/cwm/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4; S=/var/tmp/cfrisk/sysimg; k=0; n=$#
ids=($(for d in $S/data/*; do i=$(basename $d); [ -f $d/meta.npz ] && [ ! -f $S/feat/$i.pt ] && echo $i; done))
for g in "$@"; do sel=(); for j in "${!ids[@]}"; do [ $(( j % n )) -eq $k ] && sel+=(${ids[$j]}); done; CUDA_VISIBLE_DEVICES=$g python scripts/sysimg_encode.py "${sel[@]}" >> logs/sysimg/encode_$g.log 2>&1 & k=$((k+1)); done; wait; echo "$(date +%T) encoded: $(ls $S/feat/*.pt | wc -l) systems"
