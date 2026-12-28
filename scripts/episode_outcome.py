"""A71: episode-level consequence of a one-chunk decision (ManiSkill tasks). For a random subset of the test events of
(task, seed) and each of five choices (logged chunk, support, local, uniform, flip alternative from q.npz): canonical
restore of the chunk-start state, execute the choice, then continue with the behaviour policy (the event's noise level,
the same noise stream for all five choices) to the end of the 50-step episode. Stored per event and choice: success at
any step from the chunk on, success at the last step, and the final observation.
Output /var/tmp/cfrisk/epi/<task>_s<seed>.npz; one JSON line to results/episode_outcome.jsonl."""
import argparse, json, os, pickle, sys, time, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from multiprocessing import Pool
from data.queries import trans_path, QDIR, FAMS
T_EP = 50
def work(args):
    task, items = args   # (row, state, [5 chunks], sigma, t, rng_seed)
    import torch
    from envs.maniskill_env import ManiSkillEnv, TASKS
    from data.collect import load_actor
    E = ManiSkillEnv(task); actor = load_actor(TASKS[task], E.env.observation_space.shape[-1]); res = []
    for row, st, chunks, sig, t, rs in items:
        o = []
        for A in chunks:
            E.restore(st); rng = np.random.RandomState(rs); ok = False; last = False
            for a in A.reshape(-1, 7):
                _, _, _, _, info = E.step(a); last = bool(info["success"][0]); ok = ok or last
            for _ in range(T_EP - t - len(A) // 7):
                with torch.no_grad(): a = actor(E.u.get_obs().float()).numpy()[0]
                _, _, _, _, info = E.step(np.clip(a + sig * rng.randn(7), -1, 1).astype(np.float32)); last = bool(info["success"][0]); ok = ok or last
            o.append((ok, last, E.obs()))
        res.append((row, o))
    return res
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_events", type=int, default=1500); ap.add_argument("--procs", type=int, default=32); a = ap.parse_args()
    if a.seed >= 20: import heldout_guard; heldout_guard.check(a.seed)
    t0 = time.time(); D = dict(np.load(trans_path(a.task, a.seed))); Q = dict(np.load(f"{QDIR}/{a.task}/seed{a.seed}/q.npz")); ev = Q["ev"]
    idx = np.sort(np.random.RandomState(5000 + a.seed).choice(len(ev), min(a.n_events, len(ev)), replace=False))
    states = pickle.load(open(trans_path(a.task, a.seed).replace("trans.npz", "states.pkl"), "rb")); sig = D["quality"].astype(float)
    items = [(r, states[ev[i]], [D["act"][ev[i]]] + [Q[f"{f}_ap"][i] for f in FAMS], float(sig[ev[i]]), int(D["t"][ev[i]]), 7_000_003 * (a.seed + 1) + int(ev[i])) for r, i in enumerate(idx)]; del states
    with Pool(a.procs) as p: res = [x for r_ in p.map(work, [(a.task, items[k::a.procs]) for k in range(a.procs)]) for x in r_]
    res.sort(key=lambda x: x[0]); out = "/var/tmp/cfrisk/epi"; os.makedirs(out, exist_ok=True)
    succ = np.array([[c[0] for c in o] for _, o in res]); last = np.array([[c[1] for c in o] for _, o in res]); fin = np.stack([np.stack([c[2] for c in o]) for _, o in res])
    np.savez_compressed(f"{out}/{a.task}_s{a.seed}.npz", idx=idx, succ=succ, last=last, final_obs=fin, choices=np.array(["logged"] + list(FAMS)), t=D["t"][ev[idx]], sigma=sig[ev[idx]])
    rec = dict(exp="episode_outcome", task=a.task, seed=a.seed, n=len(idx), succ=succ.mean(0).tolist(), last=last.mean(0).tolist(), wall_s=time.time() - t0)
    print(json.dumps(rec)); open(os.path.join(ROOT, "results/episode_outcome.jsonl"), "a").write(json.dumps(rec) + "\n")
