"""A77: stage-1 system population on Meta-World. One system = one draw over independent axes. Writes data/systems_stage1.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = json.load(open(os.path.join(ROOT, "data/mw_split.json"))); tasks = sorted(sp["dev"] + sp["heldout"])
r = np.random.RandomState(20261229); N = 240; S = []
for i in range(N):
    dist = r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])
    S.append(dict(id=f"sys{i:04d}", task=tasks[i % 50] if i < 200 else str(r.choice(tasks)), seed=int(i), behaviour=str(r.choice(["low", "mixed", "high", "rand"])), disturbance=str(dist),
                  strength=0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])), obs_noise=float(r.choice([0.0, 0.3], p=[0.6, 0.4])), H=int(r.choice([1, 4, 8])), wm=str(r.choice(["default", "small", "frac25", "steps5k"], p=[0.4, 0.2, 0.2, 0.2]))))
json.dump(S, open(os.path.join(ROOT, "data/systems_stage1.json"), "w"), indent=0); print(len(S), S[0], S[-1])
for k in ["behaviour", "disturbance", "strength", "obs_noise", "H", "wm"]: print(k, {v: sum(s[k] == v for s in S) for v in sorted({s[k] for s in S}, key=str)})
