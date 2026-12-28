"""A83: second-engine population (ManiSkill, PhysX, released PPO experts). Same axes as data/make_systems.py except the
world-model axis (default/small only). Writes data/systems_ms.json (63 systems; 7 tasks x 9)."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = ["pullcube", "pokecube", "liftpeg", "pickcube", "pushcube", "stackcube", "rollball"]
r = np.random.RandomState(20261230); S = []
for i in range(63):
    dist = r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])
    S.append(dict(id=f"ms{i:03d}", task=tasks[i % 7], seed=int(1000 + i), behaviour=str(r.choice(["low", "mixed", "high", "rand"])), disturbance=str(dist), strength=0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])),
                  obs_noise=float(r.choice([0.0, 0.3], p=[0.6, 0.4])), H=int(r.choice([1, 4, 8])), wm=str(r.choice(["default", "small"], p=[0.7, 0.3])), engine="maniskill"))
json.dump(S, open(os.path.join(ROOT, "data/systems_ms.json"), "w"), indent=0); print(len(S), S[0])
for k in ["behaviour", "disturbance", "strength", "obs_noise", "H", "wm"]: print(k, {v: sum(s[k] == v for s in S) for v in sorted({s[k] for s in S}, key=str)})
