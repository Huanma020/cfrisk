"""Smoke test: build each of the 6 tasks, reset, step 4 steps, time it."""
import os, time, json, warnings; warnings.filterwarnings("ignore")
os.environ.setdefault("MS_ASSET_DIR", "/var/tmp/cfrisk/maniskill")
import numpy as np
out = {}
import h5py, robosuite
for t in ["lift", "can", "square"]:
    f = h5py.File(f"/var/tmp/cfrisk/robomimic/{t}/ph/low_dim_v15.hdf5", "r")
    ea = json.loads(f["data"].attrs["env_args"]); kw = dict(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    t0 = time.time(); env = robosuite.make(ea["env_name"], **kw); env.reset(); tb = time.time() - t0
    t0 = time.time()
    for _ in range(40): env.step(np.zeros(7))
    out[t] = dict(env=ea["env_name"], build_s=round(tb, 2), step_ms=round((time.time() - t0) / 40 * 1000, 2))
import gymnasium as gym, mani_skill.envs  # noqa
for e in ["PullCube-v1", "PokeCube-v1", "LiftPegUpright-v1"]:
    t0 = time.time(); env = gym.make(e, obs_mode="state", control_mode="pd_ee_delta_pose", sim_backend="physx_cpu"); env.reset(seed=0); tb = time.time() - t0
    t0 = time.time()
    for _ in range(40): env.step(np.zeros(7, dtype=np.float32))
    out[e] = dict(build_s=round(tb, 2), step_ms=round((time.time() - t0) / 40 * 1000, 2))
print(json.dumps(out, indent=1))
