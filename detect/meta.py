"""MetaCFR for robots: leave-one-task-out with NESTED config selection on the training tasks only (DESIGN 3.2, 9).

For each held-out task T:
  1. inner loop: for every config, leave each training task out in turn (train on the other training tasks), score
     mean AUROC(top-20% event error) on it; pick the config with the best inner mean. T is never looked at.
  2. train the chosen config on all training tasks (+ TwinWorld dumps if the config says so), test on T.
Per-file features: log, then rank-normalised within the file (system); target: within-file rank of log e_rr.
Configs (<= 8, DESIGN 9 budget): model {ridge with pairwise products, MLP 2x64} x training pool {robots, robots+TwinWorld}
x feature set {all, no act_dist}. Factual features only: this module never touches truth/ (targets come from dumps).
Usage: python detect/meta.py --robot_dump /var/tmp/cfrisk/dump_robot [--tw_dump /var/tmp/cfrisk/dump_g1] --out results/meta_robot.jsonl
"""
import argparse, glob, hashlib, itertools, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
from cfrisk_synth import auroc, naurc, ranks
from provenance import git_info


G3_LIST = ["act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs", "ilo_scalar", "ilo_coord",
           "rankavg"]


def unit_rank(x): return ranks(x) / max(len(x) - 1, 1)


def load(d, names_req=None):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f, allow_pickle=False); names = [str(n) for n in z["feat_names"]]
        X = np.log(np.maximum(z["X"], 1e-12))
        out.append(dict(task=str(z["mech"]), seed=int(z["seed"]), family=str(z["family"]), names=names,
                        X=np.stack([unit_rank(X[:, j]) for j in range(X.shape[1])], 1),
                        y=unit_rank(np.log(np.maximum(z["e_rr"], 1e-12))), e_rr=z["e_rr"], e_oi=z["e_oi"]))
    return out


def cols(d, feats):
    return np.stack([d["X"][:, d["names"].index(f)] if f in d["names"] else np.full(len(d["X"]), 0.5) for f in feats], 1)


def design(X):
    iu = np.triu_indices(X.shape[1], 1)
    return np.concatenate([X, X[:, iu[0]] * X[:, iu[1]]], 1)


class Ridge:
    def fit(self, X, y, reg=1e-3):
        X = design(X); self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        P = np.concatenate([(X - self.mu) / self.sd, np.ones((len(X), 1))], 1)
        self.w = np.linalg.solve(P.T @ P + reg * len(P) * np.eye(P.shape[1]), P.T @ y); return self
    def predict(self, X):
        X = design(X); return np.concatenate([(X - self.mu) / self.sd, np.ones((len(X), 1))], 1) @ self.w


class MLP:
    def fit(self, X, y, steps=3000, seed=0):
        import torch
        g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
                                       torch.nn.SiLU(), torch.nn.Linear(64, 1))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"; self.net.to(self.dev)
        Xt, yt = torch.tensor(X, dtype=torch.float32, device=self.dev), torch.tensor(y, dtype=torch.float32, device=self.dev)[:, None]
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(steps):
            i = torch.randint(0, len(Xt), (1024,), generator=g).to(self.dev)
            loss = ((self.net(Xt[i]) - yt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        return self
    def predict(self, X):
        import torch
        with torch.no_grad(): return self.net(torch.tensor(X, dtype=torch.float32, device=self.dev))[:, 0].cpu().numpy()


def train(cfg, files, feats):
    X = np.concatenate([cols(d, feats) for d in files]); y = np.concatenate([d["y"] for d in files])
    return (Ridge() if cfg["model"] == "ridge" else MLP()).fit(X, y)


def score_files(m, files, feats, rng):
    au, na = [], []
    for d in files:
        s = m.predict(cols(d, feats)); top = d["e_rr"] >= np.quantile(d["e_rr"], 0.8)
        au.append(auroc(s, top)); na.append(naurc(s, d["e_rr"], rng))
    return float(np.mean(au)), float(np.mean(na))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--robot_dump", required=True); ap.add_argument("--tw_dump", default="")
    ap.add_argument("--out", default=""); ap.add_argument("--extra", type=int, default=0); ap.add_argument("--families", nargs="+", default=["support", "local", "uniform", "flip"])
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0)
    R = [d for d in load(a.robot_dump) if d["family"] in a.families]
    TW = [d for d in load(a.tw_dump) if d["family"] in a.families] if a.tw_dump else []
    ALL = R[0]["names"]
    V1 = [f for f in ALL if f in ("act_dist", "contrast_norm", "ens_contrast", "ens_pred", "knn", "sig2_ap", "robs",
                                  "ilo_scalar", "ilo_coord", "contacts_obs")]
    # M7: v1/v2 feature sets x {with, without act_dist}; TwinWorld dumps lack v2 features, so the tw pool is dropped
    # when v2 features are present (it was never selected in the 4-task partial run anyway).
    feat_sets = {"v2": ALL, "v2_no_act_dist": [f for f in ALL if f != "act_dist"],
                 "v1": V1, "v1_no_act_dist": [f for f in V1 if f != "act_dist"]} if len(V1) < len(ALL) else \
                {"all": ALL, "no_act_dist": [f for f in ALL if f != "act_dist"]}
    pools = ["robots", "robots+tw"] if TW and len(feat_sets) == 2 else ["robots"]
    CFGS = [dict(model=m, pool=p, feats=fs) for m, p, fs in itertools.product(["ridge", "mlp"], pools, feat_sets)]
    assert len(CFGS) <= 8
    EVAL = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]          # M9: extra tasks never held out
    if not a.extra: R = [d for d in R if d["task"] in EVAL]
    tasks = [t for t in EVAL if any(d["task"] == t for d in R)]; recs = []
    for T in tasks:
        train_tasks = [t for t in tasks if t != T]
        inner = {}
        for i, cfg in enumerate(CFGS):
            vals = []
            for V in train_tasks:
                tr = [d for d in R if d["task"] not in (T, V)] + (TW if cfg["pool"] == "robots+tw" else [])
                m = train(cfg, tr, feat_sets[cfg["feats"]])
                vals.append(score_files(m, [d for d in R if d["task"] == V], feat_sets[cfg["feats"]], rng)[0])
            inner[i] = float(np.mean(vals))
        best = max(inner, key=inner.get); cfg = CFGS[best]
        tr = [d for d in R if d["task"] != T] + (TW if cfg["pool"] == "robots+tw" else [])
        m = train(cfg, tr, feat_sets[cfg["feats"]])
        te = [d for d in R if d["task"] == T]
        res = {"held_out": T, "chosen": cfg, "inner": {json.dumps(CFGS[i]): v for i, v in inner.items()}, "auroc": {}, "naurc": {}}
        res["auroc"]["meta"], res["naurc"]["meta"] = score_files(m, te, feat_sets[cfg["feats"]], rng)
        rk = lambda d: sum(d["X"][:, d["names"].index(k)] for k in ["ens_contrast", "contrast_norm", "ilo_coord"])
        for k in ["rankavg"] + ALL:
            au, na = [], []
            for d in te:
                s = rk(d) if k == "rankavg" else d["X"][:, d["names"].index(k)]
                top = d["e_rr"] >= np.quantile(d["e_rr"], 0.8); au.append(auroc(s, top)); na.append(naurc(s, d["e_rr"], rng))
            res["auroc"][k], res["naurc"][k] = float(np.mean(au)), float(np.mean(na))
        best_single = max(ALL, key=lambda k: res["auroc"][k])
        res.update(best_single=best_single, meta_minus_best=res["auroc"]["meta"] - res["auroc"][best_single],
                   meta_minus_rankavg=res["auroc"]["meta"] - res["auroc"]["rankavg"],
                   naurc_meta_lower_than_best=res["naurc"]["meta"] < min(res["naurc"][k] for k in ALL))
        # PROTOCOL_G3.md must-beat list (HANDOFF singles + rankavg); nAURC compared with the minimum over the list.
        G3L = [k for k in G3_LIST if k in res["auroc"]]
        g3b = max(G3L, key=lambda k: res["auroc"][k])
        res.update(g3_best=g3b, g3_auroc_margin=res["auroc"]["meta"] - res["auroc"][g3b],
                   g3_auroc_pass=res["auroc"]["meta"] - res["auroc"][g3b] >= 0.03,
                   g3_naurc_pass=res["naurc"]["meta"] < min(res["naurc"][k] for k in G3L))
        recs.append(res)
        print(f"{T:9s} chosen {cfg['model']}/{cfg['pool']}/{cfg['feats']}  meta {res['auroc']['meta']:.3f}  best {best_single} "
              f"{res['auroc'][best_single]:.3f} ({res['meta_minus_best']:+.3f})  rankavg {res['auroc']['rankavg']:.3f}  "
              f"nAURC meta {res['naurc']['meta']:.3f} vs best single {min(res['naurc'][k] for k in ALL):.3f}  "
              f"| G3 vs {g3b} {res['g3_auroc_margin']:+.3f} auroc_pass={res['g3_auroc_pass']} naurc_pass={res['g3_naurc_pass']}")
    if a.out:
        with open(os.path.join(ROOT, a.out), "a") as fh:
            for r in recs:
                fh.write(json.dumps({"exp": "meta_robot", "args": vars(a), **r, "wall_s": time.time() - t0, **git_info(),
                                     "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}) + "\n")


if __name__ == "__main__":
    main()
