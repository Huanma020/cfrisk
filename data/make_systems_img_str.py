"""A114: image systems with long action blocks, the regime in which the predictor is informative (development; not sealed).
Specifications only. 80 Meta-World image systems, tasks cycled over the 50 tasks, simulator seeds 8400+i, random seed 20270109.
Block length H uniform over {16, 32}; behaviour, disturbance type and strength drawn as in data/make_systems.py.
Observation noise 0 (as all image systems). Writes data/systems_img_str.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = sorted({s["task"] for s in json.load(open(os.path.join(ROOT, "data/systems_img.json")))}); assert len(tasks) == 50
r = np.random.RandomState(20270109); S = []
for i in range(80):
    dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])); beh = str(r.choice(["low", "mixed", "high", "rand"])); st = 0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])); H = int(r.choice([16, 32]))
    S.append(dict(id=f"str{1000 + i:04d}", task=tasks[i % 50], seed=8400 + i, behaviour=beh, disturbance=dist, strength=st, obs_noise=0.0, H=H, wm="default", src=None, image=True))
json.dump(S, open(os.path.join(ROOT, "data/systems_img_str.json"), "w"), indent=0); print(len(S), S[0])
for k in ["behaviour", "disturbance", "strength", "H"]: print(k, {v: sum(s[k] == v for s in S) for v in sorted({s[k] for s in S}, key=str)})
