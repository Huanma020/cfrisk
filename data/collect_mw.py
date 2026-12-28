"""A72: Meta-World transitions and counterfactual queries with exact twin outcomes, in the file formats of
data/collect.py and data/queries.py (trans.npz, q.npz), so that the frozen GPU pipeline runs unchanged.
Behaviour data: scripted expert + Gaussian action noise sigma in {0, .1, .25, .5, 1}, --eps_per_sigma episodes each,
T steps, chunks of H=4 steps. Actions (4-D) are stored padded with zeros to 7-D per step; padded dimensions are zero in
every family. Split, event choice and the local/uniform/flip alternatives use the RNG seeds of data/queries.py; support =
a fresh closed-loop chunk of the noisy expert from the restored state (as for ManiSkill).
Usage: python data/collect_mw.py --task mw_door_open --seed 0"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from data.queries import split, FAMS, DATA, QDIR
SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0]
def pad(a4): return np.concatenate([np.asarray(a4, dtype=np.float32).reshape(-1, 4), np.zeros((np.size(a4) // 4, 3), np.float32)], 1).reshape(-1)
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--H", type=int, default=4); ap.add_argument("--T", type=int, default=120)
ap.add_argument("--eps_per_sigma", type=int, default=100); ap.add_argument("--n_events", type=int, default=10000); ap.add_argument("--log", default="results/mw_collect.jsonl"); a = ap.parse_args()
assert a.seed < 20
from envs.metaworld_env import MetaWorldEnv
t0 = time.time(); E = MetaWorldEnv(a.task); H, T = a.H, a.T; base = 10 ** 6 * (a.seed + 1)
out = dict(obs=[], nxt=[], act=[], demo=[], t=[], contacts=[], quality=[], success=[]); states = []
for k, sig in enumerate(SIGMAS):
    for i in range(a.eps_per_sigma):
        ep = base + 1000 * k + i; E.reset(ep); rng = np.random.RandomState(ep % (2 ** 31)); st, ob, acts, ncs, ok = [], [E.obs()], [], [], False
        for t in range(T):
            st.append(E.get_full_state()); act = np.clip(E.expert()[:4] + sig * rng.randn(4), -1, 1).astype(np.float32); info = E.step(act)
            acts.append(act); ob.append(E.obs()); ncs.append(E.n_contacts()); ok = ok or bool(info["success"])
        for t in range(T - H + 1):
            out["obs"].append(ob[t]); out["nxt"].append(ob[t + H]); out["act"].append(pad(np.stack(acts[t:t + H]))); out["demo"].append(str(ep)); out["t"].append(t)
            out["contacts"].append(max(ncs[t:t + H])); out["quality"].append(str(sig)); out["success"].append(ok); states.append(st[t])
D = {k: np.array(v) for k, v in out.items()}; o = np.lexsort((D["t"], D["demo"].astype(np.int64))); D = {k: v[o] for k, v in D.items()}; states = [states[i] for i in o]
d = f"{DATA}/{a.task}/seed{a.seed}"; os.makedirs(d, exist_ok=True); np.savez_compressed(f"{d}/trans.npz", **D); t1 = time.time()
# replay check on 200 random transitions (exactness of the snapshot)
r = np.random.RandomState(a.seed); chk = 0.0
for j in r.choice(len(states), 200, replace=False):
    E.restore(states[j]); y, _ = E.step_chunk(D["act"][j]); chk = max(chk, float(np.abs(y - D["nxt"][j]).max()))
# queries
is_test = split(D, a.seed); te = np.where(is_test)[0]; ev = np.sort(np.random.RandomState(2000 + a.seed).choice(te, min(a.n_events, len(te)), replace=False))
r = np.random.RandomState(3000 + a.seed); A = D["act"][ev]; sd = D["act"][~is_test].std(0); mask = np.tile(np.r_[np.ones(4), np.zeros(3)], H).astype(np.float32)
APs = {"local": (np.clip(A + 0.3 * sd * r.randn(*A.shape), -1, 1) * mask).astype(np.float32), "uniform": (r.uniform(-1, 1, A.shape) * mask).astype(np.float32), "flip": (-A).astype(np.float32)}
Q = {"split_test": is_test, "ev": ev}; sig = D["quality"].astype(float); sup = []
for f in FAMS:
    Y, NC = [], []
    for i, e in enumerate(ev):
        if f == "support":
            E.restore(states[e]); rng = np.random.RandomState((int(4000 + a.seed) * 1_000_003 + int(e)) % (2 ** 31)); acts = []
            for _ in range(H):
                act = np.clip(E.expert()[:4] + sig[e] * rng.randn(4), -1, 1).astype(np.float32); acts.append(act); E.step(act)
            apc = pad(np.stack(acts)); sup.append(apc)
        else: apc = APs[f][i]
        E.restore(states[e]); y, nc = E.step_chunk(apc); Y.append(y); NC.append(nc)
    Q[f"{f}_y_cf"] = np.stack(Y); Q[f"{f}_contacts_cf"] = np.array(NC); Q[f"{f}_ap"] = np.stack(sup) if f == "support" else APs[f]
qd = f"{QDIR}/{a.task}/seed{a.seed}"; os.makedirs(qd, exist_ok=True); np.savez_compressed(f"{qd}/q.npz", **Q)
rec = dict(exp="mw_collect", task=a.task, seed=a.seed, n=len(D["t"]), n_events=len(ev), replay_maxdiff=chk, success_by_sigma={str(s): float(D["success"][D["quality"] == str(s)].mean()) for s in SIGMAS},
           const_dims=int((D["obs"].std(0) < 1e-12).sum()), wall_collect=t1 - t0, wall_s=time.time() - t0, args=vars(a))
print(json.dumps(rec)); open(os.path.join(ROOT, a.log), "a").write(json.dumps(rec) + "\n")
