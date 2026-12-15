# envs/ — robot simulator wrappers with exact full-state replay

Standalone: the two modules import only numpy/stdlib plus their simulator (no other cfrisk module). Shared read-only
with cfnoise (huan, 2026-12-15): import with `sys.path.insert(0, "/home/hmn2q/cfrisk/envs")`, do not copy-edit here.
Python: `~/envs/cfrisk-sim/bin/python` (robosuite 1.5.1, mujoco 3.3.0, mani_skill 3.0.1, sapien 3.0.3, h5py).
Changes to these files are logged in ~/cfrisk/ASSUMPTIONS.md (M4) and pushed to Huanma020/cfrisk.

## robomimic_env.RoboMimicEnv(task in {lift, can, square}, q in {ph, mh})
- Data: `$CFRISK_RM_ROOT/<task>/<q>/low_dim_v15.hdf5` (default root /var/tmp/cfrisk/robomimic).
- `load_model(demo_key)`: loads that demo's own model XML (must be called before using a demo's states).
- `reset_to_logged(demo_key, flat_state)`: load model + set the logged MuJoCo state.
- `get_full_state()` / `set_full_state(st)`: mj integration state + python state of env, robot, controllers,
  `recent_*` buffers and observables; lazily-created attributes are deleted on restore; mj_setState is re-applied
  after mj_forward.
- `obs()`: spec observation vector. `step_chunk(A)` with A of shape (H, 7) -> (obs, n_contacts).
- Verified (tests/replay_test.py, 100 states/task): same-instance and cross-instance replay error 0.0.

## maniskill_env.ManiSkillEnv(task in {pullcube, pokecube, liftpeg})
- physx_cpu, pd_ee_delta_pose, 1 env. Assets: `$MS_ASSET_DIR` (default /var/tmp/cfrisk/maniskill).
- `reset(seed)`, `step(a)`, `step_chunk(A)` -> (obs, n_contacts), `obs()`, `n_contacts()`.
- `get_full_state()` / `set_full_state(st)`: state_dict + controller tensors + elapsed steps (+ px pack).
- `restore(st)`: the canonical way to start a branch. Rebuilds the scene (`reset(seed=0, reconfigure=True)`) then
  sets the state; ~0.12 s each. Mode via `CFRISK_MS_CANON` = reconf (default) | refstep | none.
- `to_np(st)` / `from_np(st)`: numpy form for pickling / multiprocessing (round-trip exact).
- Verified: 0/100 mismatches with `restore`, replay error 0.0.

## Known limits
- ManiSkill: PhysX keeps hidden solver history, so plain `set_full_state` without `restore` is NOT exact (1–2/100
  divergences seen). Always branch via `restore`.
- ManiSkill state round-trips are not idempotent (~1.5e-8 per get/set): never re-snapshot a restored state; store
  the original snapshot and restore from it.
- Velocities are not in the ManiSkill observation vector (spec choice), only in the full state.
- RoboMimic: a state is only valid under its own demo's model XML (call load_model first).
- Single-env, CPU; no vectorised envs. Not thread-safe; use one instance per process.
