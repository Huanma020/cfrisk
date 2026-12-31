"""A101: image version of a ManiSkill system (data/systems_msimg.json): data/collect_sysms.py plus 224x224 frames of every logged
state and of every twin outcome, in the file layout of data/collect_sysimg.py so that scripts/sysimg_encode.py and
scripts/sysimg_ab.py run unchanged.  The logged episode is stepped once and its frames and observations are taken while
stepping; twin branches restore the stored state (canonical restore of envs/maniskill_env.py) and execute the alternative
block.  `replay_maxdiff` = largest difference between a replayed logged block and the logged outcome, in units of the
per-coordinate standard deviation of the H-step increment (restores in PhysX are not bit-exact).
Output $CFRISK_SYSIMG/<id>/{frames.npy, cf_<family>.npy, meta.npz}.  Run with ~/envs/cfrisk-sim."""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore"); os.environ["CFRISK_MS_RENDER"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np, torch
FAMS = ("support", "local", "uniform", "flip"); OUT = os.environ.get("CFRISK_SYSIMG", "/var/tmp/cfrisk/msimg/data"); NA = 7
BEH = {"low": [(0.0, 0), (0.1, 0)], "mixed": [(0.0, 0), (0.1, 0), (0.25, 0), (0.5, 0), (1.0, 0)], "high": [(0.5, 0), (1.0, 0)], "rand": [(1.0, 0), (1.0, 1)]}
ap = argparse.ArgumentParser(); ap.add_argument("--sys", required=True); ap.add_argument("--episodes", type=int, default=400); ap.add_argument("--T", type=int, default=60); ap.add_argument("--n_events", type=int, default=4000); a = ap.parse_args()
S = {s["id"]: s for s in json.load(open(os.path.join(ROOT, os.environ.get("IMGFILE", "data/systems_msimg.json"))))}[a.sys]; H, T = S["H"], a.T; t0 = time.time(); OD = f"{OUT}/{a.sys}"; os.makedirs(OD, exist_ok=True)
if os.path.exists(f"{OD}/meta.npz"): print("done", a.sys); sys.exit(0)
from envs.maniskill_env import ManiSkillEnv, TASKS, to_np
from data.collect import load_actor
E = ManiSkillEnv(S["task"]); actor = load_actor(TASKS[S["task"]], E.env.observation_space.shape[-1]); rs = np.random.RandomState(S["seed"] + 777)
def shot():
    im = E.env.render()[0].permute(2, 0, 1)[None].float(); return torch.nn.functional.interpolate(im, size=(224, 224), mode="area")[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
def exec_a(act, kap, bias, xi): return np.clip(act * (1 + kap) + bias + xi, -1, 1)
def policy(po, sig, rnd, rng):
    if rnd: return rng.uniform(-1, 1, NA).astype(np.float32)
    with torch.no_grad(): m = actor(po.float()).numpy()[0]
    return np.clip(m + sig * rng.randn(NA), -1, 1).astype(np.float32)
def branch(st, hidden, A, fresh=None, img=False):
    kap, bias, xi = hidden; E.restore(st); acts = []; o0 = E.obs(); i0 = shot() if img == 2 else None
    for k in range(H):
        act = policy(E.u.get_obs(), *fresh) if fresh is not None else A[k]; acts.append(act); E.step(exec_a(act, kap, bias, xi[k]))
    return (E.obs(), np.concatenate(acts), (shot() if img else None)) if img != 2 else (o0, E.obs(), i0, shot())
demos = np.arange(a.episodes); test_d = set(rs.permutation(demos)[: int(round(0.2 * a.episodes))].tolist()); modes = BEH[S["behaviour"]]
FR = np.lib.format.open_memmap(f"{OD}/frames.npy", mode="w+", dtype=np.uint8, shape=(a.episodes, T + 1, 224, 224, 3)); STATE = None
out = dict(obs=[], nxt=[], act=[], demo=[], t=[], sigma=[], rnd=[], success=[]); states = {}; hid = {}
for ep in range(a.episodes):
    sig, rnd = modes[ep % len(modes)]; po = E.reset(10 ** 6 * (S["seed"] + 1) + ep); rng = np.random.RandomState(S["seed"] * 100003 + ep); d = S["strength"]
    kap, bias = (rng.randn() * d, rng.randn(NA) * d / 2) if S["disturbance"] == "episode" else (0.0, np.zeros(NA)); xi = rng.randn(T, NA) * d if S["disturbance"] == "step" else np.zeros((T, NA))
    st, acts, ok, ob = [], [], False, [E.obs()]; FR[ep, 0] = shot()
    for t in range(T):
        if ep in test_d: st.append(to_np(E.get_full_state()))
        act = policy(po, sig, rnd, rng); po, _, _, _, info = E.step(exec_a(act, kap, bias, xi[t])); acts.append(act); ob.append(E.obs()); FR[ep, t + 1] = shot(); ok = ok or bool(info["success"][0])
    if STATE is None: STATE = np.zeros((a.episodes, T + 1, len(ob[0])))
    STATE[ep] = np.array(ob)
    for t in range(T - H + 1):
        j = len(out["t"]); out["obs"].append(ob[t]); out["nxt"].append(ob[t + H]); out["act"].append(np.concatenate(acts[t:t + H])); out["demo"].append(ep); out["t"].append(t); out["sigma"].append(sig); out["rnd"].append(rnd); out["success"].append(ok)
        if ep in test_d: states[j] = st[t]; hid[j] = (kap, bias, xi[t:t + H])
    if ep % 40 == 0: print(a.sys, "episode", ep, round(time.time() - t0), "s", flush=True)
D = {k: np.array(v) for k, v in out.items()}; N = len(D["t"]); is_test = np.array([d in test_d for d in D["demo"]]); te = np.where(is_test)[0]; inc = (D["nxt"] - D["obs"]).std(0) + 1e-9
ev = np.sort(rs.choice(te, min(a.n_events, len(te)), replace=False)); A = D["act"][ev]; keep = np.arange(0, len(ev), 2); sd = D["act"][~is_test].std(0)
APs = {"local": np.clip(A + 0.3 * sd * rs.randn(*A.shape), -1, 1).astype(np.float32), "uniform": rs.uniform(-1, 1, A.shape).astype(np.float32), "flip": (-A).astype(np.float32)}; Q = {}
for f in FAMS:
    Y, AP = [], []; CF = np.lib.format.open_memmap(f"{OD}/cf_{f}.npy", mode="w+", dtype=np.uint8, shape=(len(keep), 224, 224, 3))
    for n_, i in enumerate(keep):
        e = ev[i]; y, apc, CF[n_] = branch(states[e], hid[e], None, (float(D["sigma"][e]), int(D["rnd"][e]), np.random.RandomState(S["seed"] * 7919 + int(e))), img=True) if f == "support" else branch(states[e], hid[e], APs[f][i].reshape(H, NA), img=True); Y.append(y); AP.append(apc)
    CF.flush(); Q[f"{f}_y_cf"] = np.stack(Y); Q[f"{f}_ap"] = np.stack(AP).astype(np.float32)
# factual start and outcome of every query through the same restore as its twins (frames and observations), and the replay check: a second replay must agree
F0 = np.lib.format.open_memmap(f"{OD}/cf_fact0.npy", mode="w+", dtype=np.uint8, shape=(len(keep), 224, 224, 3)); F1 = np.lib.format.open_memmap(f"{OD}/cf_fact1.npy", mode="w+", dtype=np.uint8, shape=(len(keep), 224, 224, 3)); EO, EN, chk, drift = [], [], [], []
for n_, i in enumerate(keep):
    e = ev[i]; o0, o1, F0[n_], F1[n_] = branch(states[e], hid[e], D["act"][e].reshape(H, NA), img=2); EO.append(o0); EN.append(o1); drift.append(float((np.abs(o1 - D["nxt"][e]) / inc).max()))
    if n_ % 10 == 0: chk.append(float((np.abs(branch(states[e], hid[e], D["act"][e].reshape(H, NA))[0] - o1) / inc).max()))
F0.flush(); F1.flush(); Q["ev_obs"] = np.stack(EO); Q["ev_nxt"] = np.stack(EN)
assert S["obs_noise"] == 0; FR.flush(); ev = ev[keep]
np.savez_compressed(f"{OD}/meta.tmp.npz", state=STATE, obs=D["obs"], nxt=D["nxt"], act=D["act"], demo=D["demo"], t=D["t"], sigma=D["sigma"], rnd=D["rnd"], is_test=is_test, ev=ev, obs_true_std=D["obs"].std(0), **Q)
os.replace(f"{OD}/meta.tmp.npz", f"{OD}/meta.npz")
rec = dict(exp="collect_sysmsimg", **S, n=int(N), n_events=len(ev), replay_maxdiff=float(np.max(chk)), step_vs_restore_med=float(np.median(drift)), step_vs_restore_max=float(np.max(drift)), success=float(D["success"].mean()), obs_dim=int(STATE.shape[-1]), wall_s=time.time() - t0)
print(json.dumps(rec)); open(os.path.join(ROOT, "results/sysmsimg_collect.jsonl"), "a").write(json.dumps(rec) + "\n")
