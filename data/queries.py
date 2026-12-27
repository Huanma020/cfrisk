"""Counterfactual query sets with exact event-level twin truth (DESIGN 5, HANDOFF Days 2-7).

Per task and dev seed k:
- split: 20% of demos/episodes are test, chosen with RandomState(1000 + k) (fixes spec problem 2: split now varies
  with the seed). World models train on the other 80%.
- events: up to --n_events test transitions, chosen with RandomState(2000 + k). The SAME events are used for every
  family (paired comparison).
- families (a' is an H*7 chunk):
    support  RoboMimic: the chunk of the nearest training transition in standardised obs space from another demo
             (a fresh draw from the human behaviour policy at a similar state). ManiSkill: a fresh closed-loop chunk of
             the PPO behaviour policy with the event's own noise level sigma and new noise.
    local    a + 0.3 * sd_d * N(0, 1) per dimension (sd from training actions), clipped to [-1, 1]
    uniform  U[-1, 1]^(H*7)
    flip     -a
- twin truth: y_cf = canonical restore(chunk-start state of the event) + step a' (exact, ASSUMPTIONS M4).
  contacts_cf (max active contacts during the a' chunk) is TRUTH-side information: never a feature.
Output: QDIR/<task>/seed<k>/q.npz with split, ev (event index into trans.npz), and per family ap, y_cf, contacts_cf.
Usage: python data/queries.py --task can --seed 0 [--n_events 20000] [--procs 32]
"""
import argparse, hashlib, json, os, pickle, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from multiprocessing import Pool
from data import actnoise

DATA = os.environ.get("CFRISK_DATA", "/var/tmp/cfrisk/data")
QDIR = os.environ.get("CFRISK_QDIR", "/var/tmp/cfrisk/queries")
RM = ("lift", "can", "square", "tool_hang"); MS = ("pullcube", "pokecube", "liftpeg", "pickcube", "pushcube", "stackcube", "rollball", "placesphere", "pullcubetool", "peginsert")
FAMS = ("support", "local", "uniform", "flip")


def trans_path(task, seed):
    return f"{DATA}/{task}/trans.npz" if task in RM else f"{DATA}/{task}/seed{seed}/trans.npz"


def split(D, seed):
    demos = np.array(sorted(set(D["demo"].tolist())))
    r = np.random.RandomState(1000 + seed)
    test = set(demos[r.permutation(len(demos))[: int(round(0.2 * len(demos)))]].tolist())
    return np.array([d in test for d in D["demo"]])


def nn_support(D, is_test, ev, chunk=4096):
    """Nearest training transition (standardised obs) from a different demo, for every event."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.where(~is_test)[0]
    m, s = D["obs"][tr].mean(0), D["obs"][tr].std(0) + 1e-8
    X = torch.tensor((D["obs"][tr] - m) / s, dtype=torch.float32, device=dev)
    dem_tr = D["demo"][tr]; out = np.empty(len(ev), int)
    for i in range(0, len(ev), chunk):
        e = ev[i:i + chunk]
        Q = torch.tensor((D["obs"][e] - m) / s, dtype=torch.float32, device=dev)
        d2 = torch.cdist(Q, X)
        same = torch.tensor(dem_tr[None, :] == D["demo"][e][:, None], device=dev)
        d2[same] = float("inf")
        out[i:i + chunk] = tr[d2.argmin(1).cpu().numpy()]
    return D["act"][out]


def rm_work(args):
    task, items = args          # items: (row, demo "q/demo_k", t, ap)
    from envs.robomimic_env import RoboMimicEnv
    envs, h5 = {}, {}
    res = []
    for row, demo, t, ap in items:
        q, dk = demo.split("/")
        if q not in envs: envs[q] = RoboMimicEnv(task, q)
        E = envs[q]
        E.reset_to_logged(dk, E.h5[f"data/{dk}/states"][t])
        y, nc = E.step_chunk(actnoise.add(ap.reshape(-1, 7), demo, t))
        res.append((row, y, nc))
    return res


def ms_work(args):
    task, items, seed = args    # items: (row, state, ap or None (support: draw from policy), sigma, rng_seed)
    import torch
    from envs.maniskill_env import ManiSkillEnv, TASKS
    from data.collect import load_actor
    E = ManiSkillEnv(task); actor = None
    res = []
    for row, st, ap, sig, rs, *noise in items:
        if ap is None:                              # support: closed-loop behaviour-policy chunk from this state
            if actor is None: actor = load_actor(TASKS[task], E.env.observation_space.shape[-1])
            E.restore(st); rng = np.random.RandomState(rs); acts = []
            for _ in range(4):
                po = E.u.get_obs()
                with torch.no_grad():
                    a = actor(po.float()).numpy()[0]
                a = np.clip(a + sig * rng.randn(7), -1, 1).astype(np.float32); acts.append(a); E.step(a)
            ap = np.concatenate(acts)
        A_ = ap.reshape(-1, 7)
        if noise and noise[0] is not None: A_ = (A_ + noise[0]).astype(A_.dtype)   # A35 actuation noise
        E.restore(st); y, nc = E.step_chunk(A_)
        res.append((row, y, nc, ap))
    return res


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--task", required=True); ap_.add_argument("--seed", type=int, required=True)
    ap_.add_argument("--n_events", type=int, default=None); ap_.add_argument("--procs", type=int, default=32)
    ap_.add_argument("--log", default="results/queries.jsonl")
    a = ap_.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")); import heldout_guard; heldout_guard.check(a.seed, data_only=True)
    if a.n_events is None:   # HANDOFF: 20k is a guess, reduce if sims are slow. ManiSkill restore needs a scene rebuild
        a.n_events = 20000 if a.task in RM else 10000
    t0 = time.time()
    D = dict(np.load(trans_path(a.task, a.seed), allow_pickle=False))
    is_test = split(D, a.seed)
    te = np.where(is_test)[0]
    ev = np.sort(np.random.RandomState(2000 + a.seed).choice(te, min(a.n_events, len(te)), replace=False))
    r = np.random.RandomState(3000 + a.seed)
    A = D["act"][ev]; sd = D["act"][~is_test].std(0)
    APs = {"local": np.clip(A + 0.3 * sd * r.randn(*A.shape), -1, 1).astype(np.float32),
           "uniform": r.uniform(-1, 1, A.shape).astype(np.float32),
           "flip": (-A).astype(np.float32)}
    if a.task in RM:
        APs["support"] = nn_support(D, is_test, ev).astype(np.float32)
    out = {"split_test": is_test, "ev": ev}
    if a.task in RM:
        items = [(i * len(FAMS) + j, D["demo"][e], int(D["t"][e]), APs[f][i]) for i, e in enumerate(ev) for j, f in enumerate(FAMS)]
        chunks = [items[i::a.procs] for i in range(a.procs)]
        with Pool(a.procs) as p:
            res = [x for r_ in p.map(rm_work, [(a.task, c) for c in chunks]) for x in r_]
    else:
        with open(trans_path(a.task, a.seed).replace("trans.npz", "states.pkl"), "rb") as fh:
            states = pickle.load(fh)
        sig = D["quality"].astype(float)
        items = []
        for i, e in enumerate(ev):
            for j, f in enumerate(FAMS):
                items.append((i * len(FAMS) + j, states[e], None if f == "support" else APs[f][i], float(sig[e]),
                              int(4000 + a.seed) * 1_000_003 + int(e)) + ((actnoise.eps(D["demo"][e], D["t"][e]),) if actnoise.SIG > 0 else ()))
        del states
        chunks = [items[i::a.procs] for i in range(a.procs)]
        with Pool(a.procs) as p:
            res = [x for r_ in p.map(ms_work, [(a.task, c, a.seed) for c in chunks]) for x in r_]
    res.sort(key=lambda x: x[0])
    n, Dd = len(ev), D["obs"].shape[1]
    for j, f in enumerate(FAMS):
        rows = [x for x in res if x[0] % len(FAMS) == j]
        out[f"{f}_y_cf"] = np.stack([x[1] for x in rows])
        out[f"{f}_contacts_cf"] = np.array([x[2] for x in rows])
        out[f"{f}_ap"] = np.stack([x[3] for x in rows]) if a.task in MS and f == "support" else APs[f]
    path = f"{QDIR}/{a.task}/seed{a.seed}/q.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    from provenance import git_info
    rec = {"exp": "queries", "task": a.task, "seed": a.seed, "act_noise": actnoise.SIG, "args": vars(a), "path": path, "n_events": int(n),
           "n_test_transitions": int(len(te)), "n_train_transitions": int((~is_test).sum()), "wall_s": time.time() - t0,
           **git_info(), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "device": "cpu",
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(ROOT, a.log), "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
