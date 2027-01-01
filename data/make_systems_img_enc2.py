"""A104: image systems for encoders of other families (MAE, SigLIP 2) (development; not sealed). Specifications only.
60 Meta-World image systems, tasks cycled over the 50 tasks, simulator seeds 8100+i, random seed 20270108; all drawn as the "same values" half below.
  i < 60  "same values": behaviour, disturbance, strength as in data/make_systems.py; H uniform over {1, 4, 8, 16, 32}.
  i >= 60 "new values": H uniform over {2, 12, 24}; disturbance strength in {0.2, 0.45} (0 if none); behaviour and
          disturbance type as before.
Observation noise 0 (as all image systems). Writes data/systems_img_enc2.json."""
import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tasks = sorted({s["task"] for s in json.load(open(os.path.join(ROOT, "data/systems_img.json")))}); assert len(tasks) == 50
r = np.random.RandomState(20270108); S = []
for i in range(60):
    new = False; dist = str(r.choice(["none", "step", "episode"], p=[0.25, 0.375, 0.375])); beh = str(r.choice(["low", "mixed", "high", "rand"]))
    st = 0.0 if dist == "none" else float(r.choice([0.2, 0.45] if new else [0.1, 0.3, 0.6])); H = int(r.choice([2, 12, 24] if new else [1, 4, 8, 16, 32]))
    S.append(dict(id=f"enc{1000 + i:04d}", task=tasks[i % 50], seed=8100 + i, behaviour=beh, disturbance=dist, strength=st, obs_noise=0.0, H=H, wm="default", src=None, image=True, group="new" if new else "same"))
json.dump(S, open(os.path.join(ROOT, "data/systems_img_enc2.json"), "w"), indent=0); print(len(S), S[0], S[-1])
for nm, P in (("all", S),):
    for k in ["behaviour", "disturbance", "strength", "H"]: print(nm, k, {v: sum(s[k] == v for s in P) for v in sorted({s[k] for s in P}, key=str)})
