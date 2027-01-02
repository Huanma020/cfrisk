"""Pre-registered physical-increment series P4 of PROTOCOL_PHYS.md: system specifications only (no simulation here).
100 Meta-World image systems, tasks cycled twice over the 50 tasks, simulator seeds 9000+i, random seed 20270110.
Block length H = (1, 4, 8, 16, 32)[(i + i // 50) % 5] (20 systems each; a task gets two different block lengths).
Behaviour, disturbance type and strength drawn as for the development systems (data/make_systems.py).
Observation noise 0 (as all image systems).  Writes data/systems_img_p4.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = sorted({s["task"] for s in json.load(open(os.path.join(ROOT, "data/systems_img.json")))}); assert len(tasks) == 50
r = np.random.RandomState(20270110); S = []; HS = (1, 4, 8, 16, 32)
for i in range(100):
    dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])); beh = str(r.choice(["low", "mixed", "high", "rand"])); st = 0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6]))
    S.append(dict(id=f"p4i{i:04d}", task=tasks[i % 50], seed=9000 + i, behaviour=beh, disturbance=dist, strength=st, obs_noise=0.0, H=HS[(i + i // 50) % 5], wm="default", src=None, image=True))
json.dump(S, open(os.path.join(ROOT, "data/systems_img_p4.json"), "w"), indent=0); print(len(S), S[0], S[-1])
for k in ["behaviour", "disturbance", "strength", "H"]: print(k, {v: sum(s[k] == v for s in S) for v in sorted({s[k] for s in S}, key=str)})
