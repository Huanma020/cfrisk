"""Sealed series of PROTOCOL_POP.md: system specifications (no simulation here).
S1: 120 Meta-World systems, tasks cycled over the 50 tasks, simulator seeds 5000+i.
    i < 60  "same values": axes drawn as in data/make_systems.py.
    i >= 60 "new values": disturbance strength in {0.2, 0.45}, observation noise 0.15, block length in {2, 6},
            world model "e3" (three members) or default; behaviour and disturbance type drawn as before.
S2: 28 ManiSkill systems (the seven tasks x 4), axes as in data/make_systems_ms.py, simulator seeds 4200+i (amended from 5200+i, see PROTOCOL_POP.md).
Random seed 20270103. Writes data/systems_pop_s1.json and data/systems_pop_s2.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = json.load(open(os.path.join(ROOT, "data/mw_split.json"))); tasks = sorted(sp["dev"] + sp["heldout"])
r = np.random.RandomState(20270103); S1 = []
for i in range(120):
    new = i >= 60; dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])); beh = str(r.choice(["low", "mixed", "high", "rand"]))
    if not new: st = 0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])); on = float(r.choice([0.0, 0.3], p=[0.6, 0.4])); H = int(r.choice([1, 4, 8])); wm = str(r.choice(["default", "small", "frac25", "steps5k"], p=[0.4, 0.2, 0.2, 0.2]))
    else: st = 0.0 if dist == "none" else float(r.choice([0.2, 0.45])); on = 0.15; H = int(r.choice([2, 6])); wm = str(r.choice(["e3", "default"]))
    S1.append(dict(id=f"pa{i:04d}", task=tasks[i % 50], seed=5000 + i, behaviour=beh, disturbance=dist, strength=st, obs_noise=on, H=H, wm=wm, group="new" if new else "same", engine="metaworld"))
mt = ["pullcube", "pokecube", "liftpeg", "pickcube", "pushcube", "stackcube", "rollball"]; S2 = []
for i in range(28):
    dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375]))
    S2.append(dict(id=f"pb{i:04d}", task=mt[i % 7], seed=4200 + i, behaviour=str(r.choice(["low", "mixed", "high", "rand"])), disturbance=dist, strength=0.0 if dist == "none" else float(r.choice([0.1, 0.3, 0.6])),
                   obs_noise=float(r.choice([0.0, 0.3], p=[0.6, 0.4])), H=int(r.choice([1, 4, 8])), wm=str(r.choice(["default", "small"], p=[0.7, 0.3])), group="s2", engine="maniskill"))
json.dump(S1, open(os.path.join(ROOT, "data/systems_pop_s1.json"), "w"), indent=0); json.dump(S2, open(os.path.join(ROOT, "data/systems_pop_s2.json"), "w"), indent=0)
for nm, S in (("S1 same", S1[:60]), ("S1 new", S1[60:]), ("S2", S2)):
    print(nm, len(S), {k: {str(v): sum(s[k] == v for s in S) for v in sorted({s[k] for s in S}, key=str)} for k in ["behaviour", "disturbance", "strength", "obs_noise", "H", "wm"]})
