"""A106: image systems with four times the logged data (development; not sealed). Specifications only.
40 Meta-World specifications drawn as data/make_systems_img_enc.py (tasks cycled from index 20, simulator seeds 8200+i, random
seed 20270109), each realised twice: big<i> with 1,600 logged episodes and sml<i> with the default 400 (same seed and axes).
Order big0, big1, sml0, sml1, ... so that a split by index parity gives each node both kinds. Writes data/systems_img_big.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = sorted({s["task"] for s in json.load(open(os.path.join(ROOT, "data/systems_img.json")))}); assert len(tasks) == 50
r = np.random.RandomState(20270109); B, M = [], []
for i in range(40):
    dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])); beh = str(r.choice(["low", "mixed", "high", "rand"])); st = 0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])); H = int(r.choice([1, 4, 8, 16, 32]))
    d = dict(task=tasks[(20 + i) % 50], seed=8200 + i, behaviour=beh, disturbance=dist, strength=st, obs_noise=0.0, H=H, wm="default", src=None, image=True, group="same")
    B.append(dict(id=f"big{i:04d}", episodes=1600, **d)); M.append(dict(id=f"sml{i:04d}", episodes=400, **d))
S = []
for j in range(0, 40, 2): S += B[j:j + 2] + M[j:j + 2]
json.dump(S, open(os.path.join(ROOT, "data/systems_img_big.json"), "w"), indent=0); print(len(S), S[0], S[2])
for k in ["behaviour", "disturbance", "strength", "H"]: print(k, {v: sum(s[k] == v for s in B) for v in sorted({s[k] for s in B}, key=str)})
