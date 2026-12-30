"""A95: extend the image population along block length. 100 new systems: every one of the 50 tasks once with H = 16 and once with H = 32;
behaviour, disturbance and strength drawn as in data/make_systems.py; observation noise 0, simulator seeds 6000+i (unused elsewhere).
Appends img0240..img0339 to data/systems_img.json (the first 240 entries are not touched). Random seed 20261230."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.join(ROOT, "data/systems_img.json"); S = json.load(open(P)); assert len(S) == 240, len(S)
tasks = sorted({s["task"] for s in S}); assert len(tasks) == 50; r = np.random.RandomState(20261230)
for i in range(100):
    dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375]))
    S.append(dict(id=f"img{240 + i:04d}", task=tasks[i % 50], seed=6000 + i, behaviour=str(r.choice(["low", "mixed", "high", "rand"])), disturbance=dist,
                  strength=0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])), obs_noise=0.0, H=16 if i < 50 else 32, wm="default", src=None, image=True, group="longH"))
json.dump(S, open(P, "w"), indent=0); print(len(S), S[240], S[-1])
for k in ["behaviour", "disturbance", "strength", "H"]: print(k, {v: sum(s[k] == v for s in S[240:]) for v in sorted({s[k] for s in S[240:]}, key=str)})
