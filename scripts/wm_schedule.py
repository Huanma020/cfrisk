"""Choose the robot world-model schedule ONCE (PROTOCOL_G2.md): task can, dev seed 0, training split only,
90/10 split by demo inside the training split, validation MSE of the ensemble mean in standardised-increment units.
At most 4 configs. Usage: CUDA_VISIBLE_DEVICES=0 python scripts/wm_schedule.py --cfg 0..3"""
import argparse, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import trans_path, split
from models.world_model import WorldModel
from provenance import git_info
CFGS = [dict(steps=20000, batch=512, lr=1e-3), dict(steps=40000, batch=512, lr=1e-3),
        dict(steps=20000, batch=512, lr=3e-3), dict(steps=40000, batch=1024, lr=1e-3)]
ap = argparse.ArgumentParser(); ap.add_argument("--cfg", type=int, required=True); ap.add_argument("--task", default="can")
a = ap.parse_args(); t0 = time.time()
D = dict(np.load(trans_path(a.task, 0))); te = split(D, 0); tr = np.where(~te)[0]
demos = np.array(sorted(set(D["demo"][tr].tolist()))); r = np.random.RandomState(77)
val_d = set(demos[r.permutation(len(demos))[: len(demos) // 10]].tolist())
iv = np.array([d in val_d for d in D["demo"][tr]]); fit, val = tr[~iv], tr[iv]
wm = WorldModel(seed=0, **CFGS[a.cfg]).fit(D["obs"][fit], D["act"][fit], D["nxt"][fit])
P = wm.all_std(D["obs"][val], D["act"][val]).mean(0); Y = wm.to_std(D["obs"][val], D["nxt"][val])
Ptr = wm.all_std(D["obs"][fit[:5000]], D["act"][fit[:5000]]).mean(0); Ytr = wm.to_std(D["obs"][fit[:5000]], D["nxt"][fit[:5000]])
rec = {"exp": "wm_schedule", "task": a.task, "cfg": CFGS[a.cfg], "val_mse": float(((P - Y) ** 2).mean()),
       "train_mse": float(((Ptr - Ytr) ** 2).mean()), "n_fit": int(len(fit)), "n_val": int(len(val)), "wall_s": time.time() - t0,
       **git_info(), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
       "gpu_name": __import__("torch").cuda.get_device_name(0), "device": "cuda", "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
with open(os.path.join(ROOT, "results/wm_schedule.jsonl"), "a") as fh: fh.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
