"""RoboMimic (robosuite 1.5.1) wrapper with an EXACT full-state snapshot, for twin branches.

Why: robosuite's `sim.get_state()` holds only time/qpos/qvel. Stepping also depends on MuJoCo's solver warm-start,
`ctrl`, actuator activations, and on python-side controller state (OSC goal, gripper action, robot buffers). rn05
(~/wav_research/RESEARCH_LOG.md, round 8) saw replay mismatches of 0.46-1.5 because of this.
Snapshot = mj_getState(mjSTATE_INTEGRATION) + a copy of every plain-data attribute (arrays, numbers, strings, None,
and small containers of these) of the env, each robot, its composite controller, every part controller and gripper.

Interface (minimal, HANDOFF section 3): get_full_state(), set_full_state(s), obs(), step_chunk(A) -> (obs, n_contacts).
Observation vector follows ~/CALVERP_SPEC.md 1.1: object-state with the object quaternion at 3:7 replaced by a 6-D
rotation, then eef pos, eef 6-D rotation, gripper qpos.
"""
import copy, json, os
import numpy as np

ROOT = os.environ.get("CFRISK_RM_ROOT", "/var/tmp/cfrisk/robomimic")
PLAIN = (np.ndarray, np.generic, int, float, bool, str, type(None))


def _plain(v, depth=0):
    if isinstance(v, PLAIN):
        return True
    if depth < 2 and isinstance(v, (list, tuple)):
        return all(_plain(x, depth + 1) for x in v)
    if depth < 2 and isinstance(v, dict):
        return all(isinstance(k, str) and _plain(x, depth + 1) for k, x in v.items())
    return False


def _snap(obj):
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if _plain(v)}


def _restore(obj, d):
    for k in [k for k, v in vars(obj).items() if k not in d and _plain(v)]:
        delattr(obj, k)                      # attributes created lazily after the snapshot (e.g. gripper goal_qvel)
    for k, v in d.items():
        setattr(obj, k, copy.deepcopy(v))


def rot6_xyzw(q):
    x, y, z, w = q / (np.linalg.norm(q) + 1e-9)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R[:, :2].T.reshape(-1)


class RoboMimicEnv:
    TASKS = ("lift", "can", "square", "tool_hang")

    def __init__(self, task, q="ph"):
        import robosuite, h5py, mujoco
        self.task, self.mj = task, mujoco
        self.h5 = h5py.File(f"{ROOT}/{task}/{q}/low_dim_v15.hdf5", "r")
        ea = json.loads(self.h5["data"].attrs["env_args"])
        kw = dict(ea["env_kwargs"])
        kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
        self.env = robosuite.make(ea["env_name"], **kw)
        self.env.reset()
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.model_key, self._canon = None, None
        self._bind()

    def _bind(self):
        self.m, self.d = self.env.sim.model._model, self.env.sim.data._data
        self.nstate = self.mj.mj_stateSize(self.m, self.spec)

    def load_model(self, demo_key):
        """Load the demo's own model XML (object sizes etc. are randomised per demo; robomimic stores model_file).
        Two env instances are only comparable after loading the same model."""
        if demo_key == self.model_key:
            return
        xml = self.env.edit_model_xml(self.h5[f"data/{demo_key}"].attrs["model_file"])
        self.env.reset_from_xml_string(xml)
        self.env.sim.reset()
        self._bind()
        self.model_key = demo_key
        self._canon = None
        self._canon = self.get_full_state()          # python-side state right after loading: the canonical start

    # ---- objects whose python state matters for the next step
    def _objs(self):
        objs = [("env", self.env)]
        for i, r in enumerate(self.env.robots):
            objs.append((f"robot{i}", r))
            cc = getattr(r, "composite_controller", None)
            if cc is not None:
                objs.append((f"robot{i}.cc", cc))
                for k, c in cc.part_controllers.items():
                    objs.append((f"robot{i}.pc.{k}", c))
            for k, g in getattr(r, "gripper", {}).items() if isinstance(getattr(r, "gripper", None), dict) else []:
                objs.append((f"robot{i}.grip.{k}", g))
            for a, v in vars(r).items():                 # history buffers (recent_qpos, recent_ee_pose, ...)
                if type(v).__module__.startswith("robosuite.utils.buffers"):
                    objs.append((f"robot{i}.buf.{a}", v))
                elif isinstance(v, dict):
                    for k, b in v.items():
                        if type(b).__module__.startswith("robosuite.utils.buffers"):
                            objs.append((f"robot{i}.buf.{a}.{k}", b))
        for k, ob in getattr(self.env, "_observables", {}).items():   # sampling timers and cached values
            objs.append((f"obs.{k}", ob))
        return objs

    def get_full_state(self):
        s = np.empty(self.nstate)
        self.mj.mj_getState(self.m, self.d, s, self.spec)
        return {"model": self.model_key, "mj": s, "py": {name: _snap(o) for name, o in self._objs()}}

    def set_full_state(self, st):
        if st.get("model") is not None:
            self.load_model(st["model"])
        self.mj.mj_setState(self.m, self.d, st["mj"], self.spec)
        self.mj.mj_forward(self.m, self.d)
        self.mj.mj_setState(self.m, self.d, st["mj"], self.spec)   # mj_forward perturbs qacc_warmstart (~1e-14): re-apply
        objs = dict(self._objs())
        for name, d in st["py"].items():
            _restore(objs[name], d)

    def reset_to_logged(self, demo_key, flat_state):
        """Canonical start from a dataset state (time+qpos+qvel) of demo `demo_key`: the demo's model, python state as
        right after loading it, zero warm-start/ctrl, controller goal = current pose. The hidden part of the resulting
        full state is then the logged velocities (the 'disturbance')."""
        self.load_model(demo_key)
        self.set_full_state(self._canon)
        self.env.sim.set_state_from_flattened(flat_state)
        self.d.qacc_warmstart[:] = 0; self.d.ctrl[:] = 0
        if self.m.na: self.d.act[:] = 0
        self.env.sim.forward()
        for r in self.env.robots:
            for c in r.composite_controller.part_controllers.values():
                if hasattr(c, "reset_goal"):
                    c.update(force=True); c.reset_goal()
        return self.obs()

    def obs(self):
        o = self.env._get_observations(force_update=True)
        os_ = o["object-state"]
        obj = np.concatenate([os_[:3], rot6_xyzw(os_[3:7]), os_[7:]])
        return np.concatenate([obj, o["robot0_eef_pos"], rot6_xyzw(o["robot0_eef_quat"]), o["robot0_gripper_qpos"]])

    def step_chunk(self, A):
        """A: (H, 7). Returns obs after the chunk and the max number of active contacts seen during it."""
        nc = 0
        for a in np.asarray(A, dtype=np.float64):
            self.env.step(a)
            nc = max(nc, int(self.d.ncon))
        return self.obs(), nc
