"""A89: one official CWM predictor fit, DINOv2-S, one-frame history, final recipe (the call of experiments/3_train/predictors.py,
addressed by dataset and seed instead of an index: `--list` prints a log line first, which shifts indices taken from it; and
hand_iid25 / hand_iid75 have no DINOv2-S entry in runs.yaml). usage: python scripts/cwm_fit.py DATASET SEED"""
import fcntl, sys
import numpy as np
from cwm import io, predictor, registry
ds, seed = sys.argv[1], int(sys.argv[2]); enc = "dinov2s_cls"; r = registry.config("runs.yaml")["recipes"]["final"]
f = dict(dataset=ds, encoder=enc, seed=seed, history=1, limit=None, recipe="final"); out = registry.OUT / "fits" / registry.fit_key(f); out.mkdir(parents=True, exist_ok=True)
lock = open(out / ".lock", "w")
try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: print("running elsewhere", out.name); sys.exit(0)
if (out / "fit.pt").exists(): print("exists", out.name); sys.exit(0)
z = io.load(registry.features(ds, enc))["z"]; actions = np.load(registry.data(ds, "rollouts.npz"))["actions"]
m = predictor.fit(out, z, actions, history=1, anchor_time=registry.dataset(ds)["anchor"], anchor_only=r["anchor_only"], hidden=r["hidden"], weight_decay=r["weight_decay"], seed=seed, fit_episode_limit=None, validation_interval=r["validation_interval"], device="cuda")
print("done", out.name, "held_mse", m["held_mse"], "step", m["selected_step"], flush=True)
