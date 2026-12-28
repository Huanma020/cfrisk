"""Meta-World v3 (Sawyer, MuJoCo) wrapper with exact state snapshots, for twin branches (A72).
Observation of the pipeline = the 18 current-frame dimensions (hand xyz, gripper, object slots). Actions are 4-D
(xyz delta, gripper); the pipeline stores them padded with three zeros to the 7-D layout of the other simulators.
Task names: 'mw_<name>' with '-' replaced by '_', e.g. mw_door_open -> door-open-v3."""
import numpy as np
MDL = ("body_pos", "body_quat", "site_pos", "site_quat", "geom_pos", "geom_quat", "qpos0")   # reset_model moves objects through model fields
def env_name(task): return task[3:].replace("_", "-") + "-v3"
class MetaWorldEnv:
    def __init__(self, task):
        from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE as A
        from metaworld import policies as P
        n = env_name(task); self.env = A[n + "-goal-observable"](seed=0); e = self.env
        e._partially_observable = False; e._freeze_rand_vec = False; e._set_task_called = True; e.max_path_length = 10 ** 9
        pn = "Sawyer" + "".join(w.capitalize() for w in n.split("-")) + "Policy"; self.policy = getattr(P, {"SawyerPegInsertSideV3Policy": "SawyerPegInsertionSideV3Policy"}.get(pn, pn))()
        self.o = None
    def reset(self, seed):
        self.o, _ = self.env.reset(seed=int(seed)); return self.o
    def obs(self): return np.asarray(self.o[:18], dtype=np.float64).copy()
    def step(self, a):
        self.o, r, term, trunc, info = self.env.step(np.clip(np.asarray(a[:4], dtype=np.float32), -1, 1)); return info
    def expert(self): return np.asarray(self.policy.get_action(self.o), dtype=np.float64)
    def get_full_state(self):
        e, d = self.env, self.env.data
        return dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), mpos=d.mocap_pos.copy(), mquat=d.mocap_quat.copy(), ctrl=d.ctrl.copy(), act=d.act.copy(), time=float(d.time),
                    warm=d.qacc_warmstart.copy(), o=self.o.copy(), mdl={k: getattr(e.model, k).copy() for k in MDL}, prev=None if e._prev_obs is None else e._prev_obs.copy(), target=e._target_pos.copy(),
                    extra={k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(e).items() if k in ("obj_init_pos", "obj_init_angle", "hand_init_pos", "_last_rand_vec", "curr_path_length", "_last_stable_obs", "init_tcp", "init_left_pad", "init_right_pad", "maxPushDist", "objHeight", "heightTarget", "liftThresh", "maxDist", "target_reward", "isV2", "_handle_init_pos", "init_fingerCOM", "pickCompleted")})
    def set_full_state(self, s):
        import mujoco
        e, d = self.env, self.env.data
        for k, v in s["extra"].items(): setattr(e, k, v.copy() if isinstance(v, np.ndarray) else v)
        for k in MDL: getattr(e.model, k)[:] = s["mdl"][k]
        e._target_pos = s["target"].copy(); e._prev_obs = None if s["prev"] is None else s["prev"].copy()
        d.qpos[:] = s["qpos"]; d.qvel[:] = s["qvel"]; d.mocap_pos[:] = s["mpos"]; d.mocap_quat[:] = s["mquat"]; d.ctrl[:] = s["ctrl"]; d.act[:] = s["act"]; d.time = s["time"]; d.qacc_warmstart[:] = s["warm"]
        mujoco.mj_forward(e.model, d); d.qacc_warmstart[:] = s["warm"]; self.o = s["o"].copy()
    restore = set_full_state
    def n_contacts(self): return int(self.env.data.ncon)
    def step_chunk(self, A):
        nc = 0; ok = False
        for a in np.asarray(A).reshape(-1, 7):
            info = self.step(a); nc = max(nc, self.n_contacts()); ok = ok or bool(info["success"])
        return self.obs(), nc
