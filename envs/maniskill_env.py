"""ManiSkill3 (physx_cpu, pd_ee_delta_pose) wrapper with a full-state snapshot, for twin branches.

Snapshot = env.get_state_dict() (all actor / articulation poses, velocities, qpos, qvel; cloned) + the python/tensor
state of the agent's controllers (PD targets, start qpos, step counters) + the env's elapsed-step counter.
Observation vector follows ~/CALVERP_SPEC.md 1.1 / gen_ms.py: qpos of every articulation (sorted by name), tcp pos +
6-D rot, pos + 6-D rot of every actor (sorted). Velocities are not observed.
Interface: get_full_state(), set_full_state(s), obs(), step_chunk(A) -> (obs, n_contacts), reset(seed), step(a).
"""
import copy, os
import numpy as np

os.environ.setdefault("MS_ASSET_DIR", "/var/tmp/cfrisk/maniskill")
TASKS = {"pullcube": "PullCube-v1", "pokecube": "PokeCube-v1", "liftpeg": "LiftPegUpright-v1",
         "pickcube": "PickCube-v1", "pushcube": "PushCube-v1", "stackcube": "StackCube-v1", "rollball": "RollBall-v1",
         # A59: new tasks, PPO experts trained by us (scripts/ppo_train.py)
         "placesphere": "PlaceSphere-v1", "pullcubetool": "PullCubeTool-v1", "peginsert": "PegInsertionSide-v1"}


def rot6_wxyz(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-9)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R[:, :2].T.reshape(-1)


def _snap(obj):
    import torch
    out = {}
    for k, v in vars(obj).items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
        elif isinstance(v, (np.ndarray, np.generic, int, float, bool, type(None))):
            out[k] = copy.deepcopy(v)
    return out


def _restore(obj, d):
    import torch
    for k, v in d.items():
        cur = getattr(obj, k, None)
        if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) and cur.shape == v.shape:
            cur.copy_(v)                       # in place: other objects may hold a reference to this tensor
        else:
            setattr(obj, k, v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))


def to_np(x):
    """Full state -> picklable numpy form (tensors tagged), safe to pass through multiprocessing and to store."""
    import torch
    if isinstance(x, torch.Tensor): return {"__t__": x.detach().cpu().numpy()}
    if isinstance(x, dict): return {k: to_np(v) for k, v in x.items()}
    return x


def from_np(x):
    import torch
    if isinstance(x, dict):
        if set(x) == {"__t__"}: return torch.from_numpy(np.array(x["__t__"]))
        return {k: from_np(v) for k, v in x.items()}
    return x


class ManiSkillEnv:
    def __init__(self, task):
        import gymnasium as gym, mani_skill.envs, torch  # noqa
        torch.set_num_threads(1)
        self.task, self.torch = task, torch
        self.env = gym.make(TASKS.get(task, task), obs_mode="state", control_mode="pd_ee_delta_pose",
                            sim_backend="physx_cpu", render_mode="rgb_array" if os.environ.get("CFRISK_MS_RENDER") == "1" else None, max_episode_steps=10_000)
        self.u = self.env.unwrapped
        self.use_pack = os.environ.get("CFRISK_MS_PACK", "1") == "1"
        self.env.reset(seed=0)
        self._ref = self.get_full_state()          # fixed reference state for canonical restores
        self.canonical = os.environ.get("CFRISK_MS_CANON", "reconf")   # reconf (default) | refstep | none

    def restore(self, st):
        """Canonical restore. PhysX keeps internal history (contact/solver caches) that set_state_dict does not
        reset, so the same state restored after different histories can diverge (2/100 on LiftPeg, PokeCube).
        We first restore a fixed reference state and take one zero-action step, so the hidden history is the same
        every time, then restore `st`. All labels, replays and twin branches go through this function.
        'refstep' (restore a reference state + one zero step) still left 1-2/100 mismatches on LiftPeg/PokeCube;
        'reconf' rebuilds the PhysX scene (seed 0, the same scene every episode runs in, since plain resets do not
        reconfigure), clearing all hidden history: 0/100 mismatches, ~0.12 s per restore."""
        if self.canonical == "reconf":
            self.env.reset(seed=0, options={"reconfigure": True})
        elif self.canonical == "refstep":
            self.set_full_state(self._ref)
            self.step(np.zeros(7))
        self.set_full_state(st)

    def reset(self, seed):
        o, _ = self.env.reset(seed=int(seed))
        return o

    def _ctrls(self):
        c = self.u.agent.controller
        objs = [("agent.controller", c)]
        for k, sub in getattr(c, "controllers", {}).items():
            objs.append((f"agent.controller.{k}", sub))
        return objs

    def get_full_state(self):
        sd = self.u.get_state_dict()
        sd = {g: {k: v.clone() for k, v in d.items()} for g, d in sd.items()}
        return {"sd": sd, "px": bytes(self.u.scene.px.pack()), "ctrl": {n: _snap(o) for n, o in self._ctrls()},
                "elapsed": self.u._elapsed_steps.clone() if hasattr(self.u, "_elapsed_steps") else None}

    def set_full_state(self, st):
        if isinstance(st.get("elapsed"), dict) or any(isinstance(v, dict) and "__t__" in v for d in st["sd"].values() for v in d.values()):
            st = from_np(st)
        self.u.set_state_dict(st["sd"])
        if st.get("px") is not None and self.use_pack:
            self.u.scene.px.unpack(st["px"])       # PhysX-level state (incl. drive targets), as serialised by SAPIEN
        objs = dict(self._ctrls())
        for n, d in st["ctrl"].items():
            _restore(objs[n], d)
        if st["elapsed"] is not None:
            self.u._elapsed_steps = st["elapsed"].clone()

    def obs(self):
        sd = self.u.get_state_dict()
        parts = []
        for name in sorted(sd["articulations"]):
            v = sd["articulations"][name][0].cpu().numpy().astype(np.float64); nq = (len(v) - 13) // 2
            parts.append(v[13:13 + nq])
        tcp = self.u.agent.tcp.pose.raw_pose[0].cpu().numpy().astype(np.float64)
        parts += [tcp[:3], rot6_wxyz(tcp[3:])]
        for name in sorted(sd["actors"]):
            v = sd["actors"][name][0].cpu().numpy().astype(np.float64)
            parts += [v[:3], rot6_wxyz(v[3:7])]
        return np.concatenate(parts)

    def step(self, a):
        return self.env.step(self.torch.tensor(np.clip(a, -1, 1)[None], dtype=self.torch.float32))

    def n_contacts(self):
        try:
            return sum(1 for c in self.u.scene.px.get_contacts() if any(abs(np.asarray(p.impulse)).sum() > 0 for p in c.points))
        except Exception:
            return -1

    def step_chunk(self, A):
        nc = 0
        for a in np.asarray(A):
            self.step(a)
            nc = max(nc, self.n_contacts())
        return self.obs(), nc
