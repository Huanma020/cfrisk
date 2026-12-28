#!/usr/bin/env bash
# A89: re-collect the hand / fetch factual data in a separate directory and compare with outputs/ (two pipelines wrote the same shards on 2026-12-28 12:25).
B=/var/tmp/cfrisk/cwm; cd $B/repo; . ../venv/bin/activate; L=$HOME/cfrisk/logs/cwm; export L CWM_OUTPUTS=$B/outputs_check HF_HOME=$B/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for d in hand fetch; do for i in $(seq 0 31); do echo $d $i; done; done | xargs -P 24 -n 2 bash -c 'MUJOCO_EGL_DEVICE_ID=$(($1%4)) python experiments/2_data/collect.py $0 --index $1 > $L/check_$0_$1.log 2>&1 || echo FAILED $0 $1'
for d in hand fetch; do python experiments/2_data/collect.py $d --index 32 > $L/check_merge_$d.log 2>&1 || echo FAILED merge $d; done
python - <<'P'
import numpy as np
B="/var/tmp/cfrisk/cwm"
for d in ["hand","fetch"]:
    a,b=[np.load(f"{B}/{o}/data/{d}/frames.npy",mmap_mode="r") for o in ("outputs","outputs_check")]; bad=[]; mx=0
    for s in range(0,len(a),256):
        x,y=np.asarray(a[s:s+256]),np.asarray(b[s:s+256]); ne=(x!=y).any((2,3,4)); mx=max(mx,int(np.abs(x.astype(int)-y).max())); bad+=[(s+int(i),int(t)) for i,t in np.argwhere(ne)]
    r,q=[dict(np.load(f"{B}/{o}/data/{d}/rollouts.npz")) for o in ("outputs","outputs_check")]
    print(d,a.shape,"frames differing",len(bad),"max pixel diff",mx,"first",bad[:5],"| all-zero frames",int((np.asarray(a[:,:,::8,::8]).max((2,3,4))==0).sum()),"|",{k:(bool(np.array_equal(r[k],q[k]))) for k in r},flush=True)
P
