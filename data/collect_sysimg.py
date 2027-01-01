"""A89 step D: image version of a stage-1 system (data/systems_img.json; same spec, seed and code path as
data/collect_sys.py, new realisation: Meta-World resets are not reproducible across processes, so the episodes differ from those of the
state system `src`; half as many queries). The states are stored too, so scripts/sys_ab.py runs on the same data. Adds 224x224 frames (camera corner2, flipped upright) of every logged state and of every twin outcome, rendered
without touching the simulation. Output (node-local) $CFRISK_SYSIMG/<id>/{frames.npy (episodes, T+1, 224, 224, 3),
cf_<family>.npy (events, 224, 224, 3), meta.npz}; meta.npz is written last. Run with ~/envs/cfrisk-mw, MUJOCO_GL=egl."""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
FAMS = ("support", "local", "uniform", "flip"); OUT = os.environ.get("CFRISK_SYSIMG", "/var/tmp/cfrisk/sysimg/data")
BEH = {"low": [(0.0, 0), (0.1, 0)], "mixed": [(0.0, 0), (0.1, 0), (0.25, 0), (0.5, 0), (1.0, 0)], "high": [(0.5, 0), (1.0, 0)], "rand": [(1.0, 0), (1.0, 1)]}   # (sigma, uniform-random policy)
ap = argparse.ArgumentParser(); ap.add_argument("--sys", required=True); ap.add_argument("--episodes", type=int, default=400); ap.add_argument("--T", type=int, default=120); ap.add_argument("--n_events", type=int, default=4000); a = ap.parse_args()
S = {s["id"]: s for s in json.load(open(os.path.join(ROOT, os.environ.get("IMGFILE", "data/systems_img.json"))))}[a.sys]; a.episodes = int(S.get("episodes", a.episodes)); H, T = S["H"], a.T; t0 = time.time()      # optional spec field "episodes" (A106)
from envs.metaworld_env import MetaWorldEnv
import mujoco
E = MetaWorldEnv(S["task"]); R = mujoco.Renderer(E.env.model, 224, 224); OD = f"{OUT}/{a.sys}"; os.makedirs(OD, exist_ok=True)
if os.path.exists(f"{OD}/meta.npz"): print("done", a.sys); sys.exit(0)
def shot():
    R.update_scene(E.env.data, camera="corner2"); return R.render()[::-1]
FR = np.lib.format.open_memmap(f"{OD}/frames.npy", mode="w+", dtype=np.uint8, shape=(a.episodes, a.T + 1, 224, 224, 3)); STATE = np.zeros((a.episodes, a.T + 1, 18))
rs = np.random.RandomState(S["seed"] + 777)
def exec_a(act, kap, bias, xi): return np.clip(act * (1 + kap) + bias + xi, -1, 1)
def policy(sig, rnd, rng): return (rng.uniform(-1, 1, 4) if rnd else np.clip(E.expert()[:4] + sig * rng.randn(4), -1, 1)).astype(np.float32)
out = dict(obs=[], nxt=[], act=[], demo=[], t=[], sigma=[], rnd=[], success=[]); states = []; hid = []; modes = BEH[S["behaviour"]]
for ep in range(a.episodes):
    sig, rnd = modes[ep % len(modes)]; E.reset(10 ** 6 * (S["seed"] + 1) + ep); rng = np.random.RandomState(S["seed"] * 100003 + ep); d = S["strength"]
    kap, bias = (rng.randn() * d, rng.randn(4) * d / 2) if S["disturbance"] == "episode" else (0.0, np.zeros(4)); xi = rng.randn(T, 4) * d if S["disturbance"] == "step" else np.zeros((T, 4))
    st, ob, acts, ok = [], [E.obs()], [], False; FR[ep, 0] = shot()
    for t in range(T):
        st.append(E.get_full_state()); act = policy(sig, rnd, rng); info = E.step(exec_a(act, kap, bias, xi[t])); acts.append(act); ob.append(E.obs()); FR[ep, t + 1] = shot(); ok = ok or bool(info["success"])
    STATE[ep] = np.array(ob)
    for t in range(T - H + 1):
        out["obs"].append(ob[t]); out["nxt"].append(ob[t + H]); out["act"].append(np.concatenate(acts[t:t + H])); out["demo"].append(ep); out["t"].append(t); out["sigma"].append(sig); out["rnd"].append(rnd); out["success"].append(ok)
        states.append(st[t]); hid.append((kap, bias, xi[t:t + H]))
D = {k: np.array(v) for k, v in out.items()}; N = len(D["t"])
LAM = float(S.get("unshared", 0.0))      # A111: share of the step disturbance that is redrawn in a twin branch (same marginal law; the factual logs do not change)
def branch(j, A, fresh=None, img=False, twin=None):   # restore transition j and execute chunk A (H,4) under j's hidden disturbance; fresh=(sig, rnd, rng): closed-loop policy chunk; twin: seed of the redrawn share
    kap, bias, xi = hid[j]; E.restore(states[j]); acts = []
    if twin is not None and LAM > 0 and S["disturbance"] == "step": xi = np.sqrt(1 - LAM ** 2) * xi + LAM * np.random.RandomState(twin).randn(*xi.shape) * S["strength"]
    for k in range(H):
        act = policy(*fresh) if fresh is not None else A[k]; acts.append(act); E.step(exec_a(act, kap, bias, xi[k]))
    return E.obs(), np.concatenate(acts), (shot() if img else None)
chk = max(float(np.abs(branch(j, D["act"][j].reshape(H, 4))[0] - D["nxt"][j]).max()) for j in rs.choice(N, 200, replace=False))
# observation noise: shared realisation per (episode, time); scale relative to the H-step increment std per dimension
inc = (D["nxt"] - D["obs"]).std(0); nz = rs.randn(a.episodes, T + 1, D["obs"].shape[1]) * S["obs_noise"] * inc; n0 = nz[D["demo"], D["t"]]; n1 = nz[D["demo"], D["t"] + H]
demos = np.arange(a.episodes); test_d = set(rs.permutation(demos)[: int(round(0.2 * a.episodes))].tolist()); is_test = np.array([d in test_d for d in D["demo"]]); te = np.where(is_test)[0]
ev = np.sort(rs.choice(te, min(a.n_events, len(te)), replace=False)); A = D["act"][ev]; keep = np.arange(0, len(ev), 2); sd = D["act"][~is_test].std(0)
APs = {"local": np.clip(A + 0.3 * sd * rs.randn(*A.shape), -1, 1).astype(np.float32), "uniform": rs.uniform(-1, 1, A.shape).astype(np.float32), "flip": (-A).astype(np.float32)}; Q = {}
for f in FAMS:
    Y, AP = [], []; CF = np.lib.format.open_memmap(f"{OD}/cf_{f}.npy", mode="w+", dtype=np.uint8, shape=(len(keep), 224, 224, 3))
    for n_, i in enumerate(keep):
        e = ev[i]; y, apc, CF[n_] = branch(e, None, (float(D["sigma"][e]), int(D["rnd"][e]), np.random.RandomState(S["seed"] * 7919 + int(e))), img=True, twin=S["seed"] * 104729 + 4 * int(e)) if f == "support" else branch(e, APs[f][i].reshape(H, 4), img=True, twin=S["seed"] * 104729 + 4 * int(e) + 1 + FAMS.index(f)); Y.append(y); AP.append(apc)
    CF.flush()
    Q[f"{f}_y_cf"] = np.stack(Y); Q[f"{f}_ap"] = np.stack(AP).astype(np.float32)
assert S["obs_noise"] == 0; FR.flush(); ev = ev[keep]
np.savez_compressed(f"{OD}/meta.tmp.npz", state=STATE, obs=D["obs"], nxt=D["nxt"], act=D["act"], demo=D["demo"], t=D["t"], sigma=D["sigma"], rnd=D["rnd"], is_test=is_test, ev=ev, obs_true_std=D["obs"].std(0), **Q)
os.replace(f"{OD}/meta.tmp.npz", f"{OD}/meta.npz")
rec = dict(exp="collect_sysimg", **S, n=int(N), n_events=len(ev), replay_maxdiff=chk, success=float(D["success"].mean()), wall_s=time.time() - t0)
print(json.dumps(rec)); open(os.path.join(ROOT, "results/sysimg_collect.jsonl"), "a").write(json.dumps(rec) + "\n")
