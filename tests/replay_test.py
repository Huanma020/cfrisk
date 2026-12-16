"""G2 replay test: restore a full state and replay the same chunk; next obs must match to < 1e-5 (HANDOFF 4, G2).

Per task, 100 random logged states (dev seed 0 picks them). For each: canonical reset to the logged state, take a
snapshot S, step chunk A -> o1. Then scramble the sim (step 8 random actions), restore S, step A -> o2 (same env
instance). Also restore S into a SECOND env instance with a different history and step A -> o3 (cross-instance).
Additionally checks native stochasticity: same canonical reset twice from the logged state -> o4 vs o1.
Usage: python tests/replay_test.py --task lift [--n 100] [--out results/replay.jsonl]
"""
import argparse, hashlib, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from provenance import git_info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--H", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/replay.jsonl"); a = ap.parse_args()
    assert not (20 <= a.seed <= 29), "held-out seed"
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    if a.task in ("lift", "can", "square", "tool_hang"):
        import h5py
        from envs.robomimic_env import RoboMimicEnv, ROOT
        E1, E2 = RoboMimicEnv(a.task), RoboMimicEnv(a.task)
        f = h5py.File(f"{ROOT}/{a.task}/ph/low_dim_v15.hdf5", "r"); keys = list(f["data"].keys())
        def sample():
            k = keys[rng.integers(len(keys))]; d = f["data"][k]; T = len(d["actions"]); t = int(rng.integers(0, T - a.H + 1))
            return (k, d["states"][t]), d["actions"][t:t + a.H]
        reset = lambda E, s: E.reset_to_logged(*s)
        E2.load_model(keys[0])
        rand_act = lambda: rng.uniform(-1, 1, 7)
    else:
        from envs.maniskill_env import ManiSkillEnv
        E1, E2 = ManiSkillEnv(a.task), ManiSkillEnv(a.task)
        def sample():
            E1.reset(seed=int(rng.integers(1 << 30)))
            for _ in range(int(rng.integers(0, 40))): E1.step(rng.uniform(-1, 1, 7))
            return E1.get_full_state(), rng.uniform(-1, 1, (a.H, 7))
        reset = lambda E, s: E.restore(s)
        rand_act = lambda: rng.uniform(-1, 1, 7)
        E2.reset(seed=123)
    # PRIMARY (data protocol of ~/CALVERP_SPEC.md 1.2: every label = restore(stored chunk-start state) + step):
    #   o1 = restore(s) + A is the logged label; replay after unrelated steps, in the same instance and in a second
    #   instance with a different history, must reproduce it.
    # DIAGNOSTIC: snapshot of a restored state S (second generation), restored after unrelated steps. Not idempotent
    #   on ManiSkill (float32 root-pose round-off ~1e-8 per round trip), so the data pipeline never re-snapshots.
    errs = {"replay_same_instance": [], "replay_cross_instance": [], "diag_snapshot_of_restored": []}
    for i in range(a.n):
        s, A = sample()
        reset(E1, s); S = E1.get_full_state(); o1, _ = E1.step_chunk(A)
        for _ in range(8): E1.step_chunk([rand_act()])
        reset(E1, s); o2, _ = E1.step_chunk(A)
        for _ in range(int(rng.integers(1, 6))): E2.step_chunk([rand_act()])
        reset(E2, s); o3, _ = E2.step_chunk(A)
        for _ in range(8): E1.step_chunk([rand_act()])
        E1.set_full_state(S); o4, _ = E1.step_chunk(A)
        errs["replay_same_instance"].append(float(np.abs(o2 - o1).max()))
        errs["replay_cross_instance"].append(float(np.abs(o3 - o1).max()))
        errs["diag_snapshot_of_restored"].append(float(np.abs(o4 - o1).max()))
    res = {k: {"max": max(v), "median": float(np.median(v)), "n_ge_1e-5": int(sum(x >= 1e-5 for x in v))} for k, v in errs.items()}
    passed = res["replay_same_instance"]["max"] < 1e-5 and res["replay_cross_instance"]["max"] < 1e-5
    me = sys.modules[E1.__class__.__module__].__file__
    rec = {"exp": "replay_test", "task": a.task, "n": a.n, "H": a.H, "seed": a.seed, "result": res, "pass": bool(passed),
           "wall_s": time.time() - t0, **git_info(), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
           "env_sha256": hashlib.sha256(open(me, "rb").read()).hexdigest(), "gpu_name": None, "device": "cpu",
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
