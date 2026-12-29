"""A77: data + twin outcomes for one stage-1 system (data/systems_stage1.json). Meta-World, exact snapshot restore.
Axes: behaviour data, hidden actuation disturbance (shared by the factual and the twin branch, never observed),
observation noise (shared realisation), chunk length H. Output ~/cfrisk_data/sys1/data/<id>.npz with
obs, nxt, act (N, H*4), demo, t, sigma, test split, ev, and per family ap, y_cf; plus the replay check."""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
FAMS = ("support", "local", "uniform", "flip"); OUT = os.path.expanduser(os.environ.get("CFRISK_SYS", "~/cfrisk_data/sys1/data"))
BEH = {"low": [(0.0, 0), (0.1, 0)], "mixed": [(0.0, 0), (0.1, 0), (0.25, 0), (0.5, 0), (1.0, 0)], "high": [(0.5, 0), (1.0, 0)], "rand": [(1.0, 0), (1.0, 1)]}   # (sigma, uniform-random policy)
ap = argparse.ArgumentParser(); ap.add_argument("--sys", required=True); ap.add_argument("--episodes", type=int, default=400); ap.add_argument("--T", type=int, default=120); ap.add_argument("--n_events", type=int, default=4000); a = ap.parse_args()
S = {s["id"]: s for s in json.load(open(os.path.join(ROOT, os.environ.get("SYSFILE", "data/systems_stage1.json"))))}[a.sys]; H, T = S["H"], a.T; t0 = time.time()
from envs.metaworld_env import MetaWorldEnv
E = MetaWorldEnv(S["task"]); rs = np.random.RandomState(S["seed"] + 777)
def exec_a(act, kap, bias, xi): return np.clip(act * (1 + kap) + bias + xi, -1, 1)
def policy(sig, rnd, rng): return (rng.uniform(-1, 1, 4) if rnd else np.clip(E.expert()[:4] + sig * rng.randn(4), -1, 1)).astype(np.float32)
out = dict(obs=[], nxt=[], act=[], demo=[], t=[], sigma=[], rnd=[], success=[]); states = []; hid = []; modes = BEH[S["behaviour"]]
for ep in range(a.episodes):
    sig, rnd = modes[ep % len(modes)]; E.reset(10 ** 6 * (S["seed"] + 1) + ep); rng = np.random.RandomState(S["seed"] * 100003 + ep); d = S["strength"]
    kap, bias = (rng.randn() * d, rng.randn(4) * d / 2) if S["disturbance"] == "episode" else (0.0, np.zeros(4)); xi = rng.randn(T, 4) * d if S["disturbance"] == "step" else np.zeros((T, 4))
    st, ob, acts, ok = [], [E.obs()], [], False
    for t in range(T):
        st.append(E.get_full_state()); act = policy(sig, rnd, rng); info = E.step(exec_a(act, kap, bias, xi[t])); acts.append(act); ob.append(E.obs()); ok = ok or bool(info["success"])
    for t in range(T - H + 1):
        out["obs"].append(ob[t]); out["nxt"].append(ob[t + H]); out["act"].append(np.concatenate(acts[t:t + H])); out["demo"].append(ep); out["t"].append(t); out["sigma"].append(sig); out["rnd"].append(rnd); out["success"].append(ok)
        states.append(st[t]); hid.append((kap, bias, xi[t:t + H]))
D = {k: np.array(v) for k, v in out.items()}; N = len(D["t"])
def branch(j, A, fresh=None):   # restore transition j and execute chunk A (H,4) under j's hidden disturbance; fresh=(sig, rnd, rng): closed-loop policy chunk
    kap, bias, xi = hid[j]; E.restore(states[j]); acts = []
    for k in range(H):
        act = policy(*fresh) if fresh is not None else A[k]; acts.append(act); E.step(exec_a(act, kap, bias, xi[k]))
    return E.obs(), np.concatenate(acts)
chk = max(float(np.abs(branch(j, D["act"][j].reshape(H, 4))[0] - D["nxt"][j]).max()) for j in rs.choice(N, 200, replace=False))
# observation noise: shared realisation per (episode, time); scale relative to the H-step increment std per dimension
inc = (D["nxt"] - D["obs"]).std(0); nz = rs.randn(a.episodes, T + 1, D["obs"].shape[1]) * S["obs_noise"] * inc; n0 = nz[D["demo"], D["t"]]; n1 = nz[D["demo"], D["t"] + H]
demos = np.arange(a.episodes); test_d = set(rs.permutation(demos)[: int(round(0.2 * a.episodes))].tolist()); is_test = np.array([d in test_d for d in D["demo"]]); te = np.where(is_test)[0]
ev = np.sort(rs.choice(te, min(a.n_events, len(te)), replace=False)); A = D["act"][ev]; sd = D["act"][~is_test].std(0)
APs = {"local": np.clip(A + 0.3 * sd * rs.randn(*A.shape), -1, 1).astype(np.float32), "uniform": rs.uniform(-1, 1, A.shape).astype(np.float32), "flip": (-A).astype(np.float32)}; Q = {}
for f in FAMS:
    Y, AP = [], []
    for i, e in enumerate(ev):
        y, apc = branch(e, None, (float(D["sigma"][e]), int(D["rnd"][e]), np.random.RandomState(S["seed"] * 7919 + int(e)))) if f == "support" else branch(e, APs[f][i].reshape(H, 4)); Y.append(y); AP.append(apc)
    Q[f"{f}_y_cf"] = np.stack(Y) + n1[ev]; Q[f"{f}_ap"] = np.stack(AP).astype(np.float32)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(f"{OUT}/{a.sys}.npz", obs=D["obs"] + n0, nxt=D["nxt"] + n1, act=D["act"], demo=D["demo"], t=D["t"], sigma=D["sigma"], rnd=D["rnd"], is_test=is_test, ev=ev, obs_true_std=D["obs"].std(0), **Q)
rec = dict(exp="collect_sys", **S, n=int(N), n_events=len(ev), replay_maxdiff=chk, success=float(D["success"].mean()), wall_s=time.time() - t0)
print(json.dumps(rec)); open(os.path.join(ROOT, os.environ.get("CFRISK_COLLECT_LOG", "results/sys1_collect.jsonl")), "a").write(json.dumps(rec) + "\n")
