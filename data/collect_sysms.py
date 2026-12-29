"""A83: data + twin outcomes for one ManiSkill system (data/systems_ms.json). Mirrors data/collect_sys.py:
behaviour data (PPO expert + Gaussian noise, or uniform-random episodes), hidden actuation disturbance shared by the
factual and the twin branch, observation noise (shared realisation), chunk length H. All labels (factual and twin) go
through the canonical restore of envs/maniskill_env.py. Output ~/cfrisk_data/sysms/data/<id>.npz."""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, torch
FAMS = ("support", "local", "uniform", "flip"); OUT = os.path.expanduser(os.environ.get("CFRISK_SYS", "~/cfrisk_data/sysms/data")); NA = 7
BEH = {"low": [(0.0, 0), (0.1, 0)], "mixed": [(0.0, 0), (0.1, 0), (0.25, 0), (0.5, 0), (1.0, 0)], "high": [(0.5, 0), (1.0, 0)], "rand": [(1.0, 0), (1.0, 1)]}
ap = argparse.ArgumentParser(); ap.add_argument("--sys", required=True); ap.add_argument("--episodes", type=int, default=240); ap.add_argument("--T", type=int, default=60); ap.add_argument("--n_events", type=int, default=2000); a = ap.parse_args()
S = {s["id"]: s for s in json.load(open(os.path.join(ROOT, os.environ.get("SYSFILE", "data/systems_ms.json"))))}[a.sys]; H, T = S["H"], a.T; t0 = time.time()
from envs.maniskill_env import ManiSkillEnv, TASKS, to_np
from data.collect import load_actor
E = ManiSkillEnv(S["task"]); actor = load_actor(TASKS[S["task"]], E.env.observation_space.shape[-1]); rs = np.random.RandomState(S["seed"] + 777)
def exec_a(act, kap, bias, xi): return np.clip(act * (1 + kap) + bias + xi, -1, 1)
def policy(po, sig, rnd, rng):
    if rnd: return rng.uniform(-1, 1, NA).astype(np.float32)
    with torch.no_grad(): m = actor(po.float()).numpy()[0]
    return np.clip(m + sig * rng.randn(NA), -1, 1).astype(np.float32)
def branch(st, hidden, A, fresh=None):   # canonical restore of st, execute chunk A (H,7) under the hidden disturbance; fresh=(sig, rnd, rng): closed-loop policy chunk
    kap, bias, xi = hidden; E.restore(st); o0 = E.obs(); acts = []
    for k in range(H):
        act = policy(E.u.get_obs(), *fresh) if fresh is not None else A[k]; acts.append(act); E.step(exec_a(act, kap, bias, xi[k]))
    return o0, E.obs(), np.concatenate(acts)
demos = np.arange(a.episodes); test_d = set(rs.permutation(demos)[: int(round(0.2 * a.episodes))].tolist()); modes = BEH[S["behaviour"]]
out = dict(obs=[], nxt=[], act=[], demo=[], t=[], sigma=[], rnd=[], success=[]); states = {}; hid = {}
for ep in range(a.episodes):
    sig, rnd = modes[ep % len(modes)]; po = E.reset(10 ** 6 * (S["seed"] + 1) + ep); rng = np.random.RandomState(S["seed"] * 100003 + ep); d = S["strength"]
    kap, bias = (rng.randn() * d, rng.randn(NA) * d / 2) if S["disturbance"] == "episode" else (0.0, np.zeros(NA)); xi = rng.randn(T, NA) * d if S["disturbance"] == "step" else np.zeros((T, NA))
    st, acts, ok = [], [], False
    for t in range(T):
        st.append(E.get_full_state()); act = policy(po, sig, rnd, rng); po, _, _, _, info = E.step(exec_a(act, kap, bias, xi[t])); acts.append(act); ok = ok or bool(info["success"][0])
    for t in range(T - H + 1):
        o0, oH, _ = branch(st[t], (kap, bias, xi[t:t + H]), np.stack(acts[t:t + H])); j = len(out["t"])
        out["obs"].append(o0); out["nxt"].append(oH); out["act"].append(np.concatenate(acts[t:t + H])); out["demo"].append(ep); out["t"].append(t); out["sigma"].append(sig); out["rnd"].append(rnd); out["success"].append(ok)
        if ep in test_d: states[j] = to_np(st[t]); hid[j] = (kap, bias, xi[t:t + H])
    if ep % 40 == 0: print(a.sys, "episode", ep, round(time.time() - t0), "s", flush=True)
D = {k: np.array(v) for k, v in out.items()}; N = len(D["t"]); is_test = np.array([d in test_d for d in D["demo"]]); te = np.where(is_test)[0]
chk = max(float(np.abs(branch(states[j], hid[j], D["act"][j].reshape(H, NA))[1] - D["nxt"][j]).max()) for j in rs.choice(te, min(100, len(te)), replace=False))
inc = (D["nxt"] - D["obs"]).std(0); nz = rs.randn(a.episodes, T + 1, D["obs"].shape[1]) * S["obs_noise"] * inc; n0 = nz[D["demo"], D["t"]]; n1 = nz[D["demo"], D["t"] + H]
ev = np.sort(rs.choice(te, min(a.n_events, len(te)), replace=False)); A = D["act"][ev]; sd = D["act"][~is_test].std(0)
APs = {"local": np.clip(A + 0.3 * sd * rs.randn(*A.shape), -1, 1).astype(np.float32), "uniform": rs.uniform(-1, 1, A.shape).astype(np.float32), "flip": (-A).astype(np.float32)}; Q = {}
for f in FAMS:
    Y, AP = [], []
    for i, e in enumerate(ev):
        _, y, apc = branch(states[e], hid[e], None, (float(D["sigma"][e]), int(D["rnd"][e]), np.random.RandomState(S["seed"] * 7919 + int(e)))) if f == "support" else branch(states[e], hid[e], APs[f][i].reshape(H, NA)); Y.append(y); AP.append(apc)
    Q[f"{f}_y_cf"] = np.stack(Y) + n1[ev]; Q[f"{f}_ap"] = np.stack(AP).astype(np.float32)
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(f"{OUT}/{a.sys}.npz", obs=D["obs"] + n0, nxt=D["nxt"] + n1, act=D["act"], demo=D["demo"], t=D["t"], sigma=D["sigma"], rnd=D["rnd"], is_test=is_test, ev=ev, obs_true_std=D["obs"].std(0), **Q)
rec = dict(exp="collect_sysms", **S, n=int(N), n_events=len(ev), replay_maxdiff=chk, success=float(D["success"].mean()), wall_s=time.time() - t0)
print(json.dumps(rec)); open(os.path.join(ROOT, os.environ.get("CFRISK_COLLECT_LOG", "results/sysms_collect.jsonl")), "a").write(json.dumps(rec) + "\n")
