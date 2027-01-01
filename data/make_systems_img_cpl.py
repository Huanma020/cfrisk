"""A111: image systems in which the two branches share only part of the step disturbance (development; not sealed).
20 Meta-World specifications with step disturbances (strength 0.3 or 0.6; behaviour and block length H in {1, 4, 8, 16} drawn
at random; tasks cycled from index 10; simulator seeds 8300+i; random seed 20270110), each realised with unshared share
0, 0.5 and 1: in a twin branch the step disturbance is sqrt(1 - l^2) xi + l xi', xi' redrawn (data/collect_sysimg.py, field
"unshared"). The three versions of a specification have identical factual logs. Writes data/systems_img_cpl.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = sorted({s["task"] for s in json.load(open(os.path.join(ROOT, "data/systems_img.json")))}); r = np.random.RandomState(20270110); S = []
for i in range(20):
    d = dict(task=tasks[(10 + i) % 50], seed=8300 + i, behaviour=str(r.choice(["low", "mixed", "high", "rand"])), disturbance="step", strength=float(r.choice([0.3, 0.6])), obs_noise=0.0, H=int(r.choice([1, 4, 8, 16])), wm="default", src=None, image=True, group="same")
    for l in (0.0, 0.5, 1.0): S.append(dict(id=f"cpl{i:02d}_{int(l * 100):03d}", unshared=l, **d))
json.dump(S, open(os.path.join(ROOT, "data/systems_img_cpl.json"), "w"), indent=0); print(len(S), S[0], S[2])
for k in ["behaviour", "strength", "H"]: print(k, {v: sum(s[k] == v for s in S) // 3 for v in sorted({s[k] for s in S}, key=str)})
