#!/usr/bin/env bash
# A89: CWM official code (galilai-group/counterfactual-WM) in its own venv on rn05 node-local disk. Approved by the user 2026-12-28.
set -e; B=/var/tmp/cfrisk/cwm; cd $B
export PIP_CACHE_DIR=$B/pipcache HF_HOME=$B/hf TMPDIR=$B/tmp; mkdir -p $TMPDIR
[ -d venv ] || ~/.conda/envs/qcpu/bin/python3.11 -m venv venv
. venv/bin/activate; pip install -q --upgrade pip
cd repo; pip install -q -r requirements.txt; pip install -q --no-deps -e .
python experiments/1_checkpoints/download.py dinov2s_cls dinov2b_cls cup
python -c "import torch, mujoco, cwm; print('torch', torch.__version__, torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
du -sh $B/venv $B/hf $B/pipcache; echo CWM INSTALL DONE $(date +%T)
