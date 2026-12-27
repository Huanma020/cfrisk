"""PROTOCOL_FINAL4, gain correction (criteria K1-K4). For each of the eleven tasks the corrector is trained on the
development dumps (dump_dec2: six evaluation tasks; dump_dec2x: five extra tasks; seeds --train_seeds) of the other ten
tasks and applied to the target's held-out files in --test_dump. No held-out twin outcome enters training.
Method: XGBoost, pseudo-Huber, fixed defaults, twelve signed_ratio inputs (identical to scripts/dec_corr_abl.py).
Baselines: residual reuse (gh), model prediction (goi), their average (avg), cross-task linear map (lin), XGBoost on the
three signed inputs (signed), XGBoost on ten base features + g^/s (base); reported: MLP on the method's inputs (mlp).
The dev rehearsal overrides --train_seeds / --test_dump / --test_dumpx / --seeds6 / --seedsx."""
import argparse, json, os, sys
import numpy as np, xgboost as xgb
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--train_seeds", default="0,1,2,3,4,5,6,7,8,9"); ap.add_argument("--test_dump", default="/var/tmp/cfrisk/dump_dec2_final4")
ap.add_argument("--test_dumpx", default=""); ap.add_argument("--seeds6", default="50,51,52,53,54,55,56,57,58,59"); ap.add_argument("--seedsx", default="50,51,52,53,54")
ap.add_argument("--out", default="results/final4_gain.jsonl"); ap.add_argument("--mlp", type=int, default=1)
ap.add_argument("--k2", default="signed", help="strongest simple baseline, fixed at the tag from development seeds"); a = ap.parse_args()
L = lambda s: [int(x) for x in s.split(",")]; TRS, S6, SX = L(a.train_seeds), L(a.seeds6), L(a.seedsx)
if min(S6 + SX) >= 20: sys.path.insert(0, os.path.join(ROOT, "code")); import heldout_guard; heldout_guard.check(min(S6 + SX))
rk = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable") / max(len(x) - 1, 1); FAMS = ["support", "local", "uniform", "flip"]
SIX = ["can", "lift", "liftpeg", "pokecube", "pullcube", "square"]; NEW = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]; TASKS = SIX + NEW
RAW = ["ens_contrast", "contrast_norm", "robs", "gh_abs", "cost_obs", "ens_g_std", "goi_diff", "sig2_ap", "ens_pred"]
def load(dump, T, s):
    out = []
    for f in FAMS:
        z = np.load(f"{dump}/{T}_s{s}_{f}.npz", allow_pickle=True); sc = z["gh"].std() + 1e-9; n = [str(x) for x in z["feat_names"]]
        raw = {k: z["X"][:, n.index(k)] for k in RAW}; lg = lambda u, v: np.clip(np.log((u + 1e-12) / (v + 1e-12)), -15, 15)
        ratio = np.stack([lg(raw["ens_contrast"], raw["contrast_norm"]), lg(raw["robs"], raw["contrast_norm"]), lg(raw["goi_diff"], raw["gh_abs"]), lg(raw["gh_abs"], raw["cost_obs"]), lg(raw["ens_g_std"], raw["cost_obs"]),
                          lg(raw["ens_pred"], raw["contrast_norm"]), lg(raw["sig2_ap"], raw["contrast_norm"]), lg(raw["ens_g_std"], sc), lg(raw["cost_obs"], sc)], 1)
        sg = np.stack([z["gh"] / sc, z["gh_oi"] / sc, np.clip(z["g_tstat"], -20, 20)], 1)
        out.append(dict(task=T, seed=s, fam=f, sg=sg, I={"method": np.concatenate([sg, ratio], 1), "signed": sg, "base": np.concatenate([np.stack([rk(z["X"][:, j]) for j in range(10)], 1), sg[:, :1]], 1)},
                        g=z["g"], gh=z["gh"], goi=z["gh_oi"], sc=sc))
    return out
TR = [d for T in SIX for s in TRS for d in load("/var/tmp/cfrisk/dump_dec2", T, s)] + [d for T in NEW for s in TRS for d in load("/var/tmp/cfrisk/dump_dec2x", T, s)]
TE = [d for T in SIX for s in S6 for d in load(a.test_dump, T, s)] + [d for T in NEW for s in SX for d in load(a.test_dumpx or a.test_dump, T, s)]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device="cuda", random_state=0, objective="reg:pseudohubererror")
KEYS = ["gh", "goi", "avg", "lin", "signed", "base", "method"] + (["mlp"] if a.mlp else []); out = {}
def record(acc, k, d, v):
    g = d["g"]; s = d["seed"]
    acc.setdefault("ope_" + k, {}).setdefault(s, []).append(abs(v.mean() - g.mean())); acc.setdefault("rmse_" + k, {}).setdefault(s, []).append(np.sqrt(np.mean((v - g) ** 2)) / d["sc"])
    pts = [(np.mean((v > t) * (g < 0)), np.mean((v > t) * g)) for t in np.quantile(v, np.linspace(0, 0.995, 100))]
    for B in [0.02, 0.06]: acc.setdefault(f"gain{B}_" + k, {}).setdefault(s, []).append(max([gg for hh, gg in pts if hh <= B] + [0.0]) / d["sc"])
for T in TASKS:
    tr = [d for d in TR if d["task"] != T]; te = [d for d in TE if d["task"] == T]; ytr = np.concatenate([d["g"] / d["sc"] for d in tr]); acc = {}; pred = {}
    for k in ["method", "signed", "base"]:
        m = xgb.XGBRegressor(**P).fit(np.concatenate([d["I"][k] for d in tr]), ytr); pred[k] = [m.predict(d["I"][k]) * d["sc"] for d in te]
    Lm = np.concatenate([np.concatenate([d["sg"][:, :2], np.ones((len(d["g"]), 1))], 1) for d in tr]); w = np.linalg.lstsq(Lm, ytr, rcond=None)[0]
    pred["lin"] = [(d["sg"][:, :2] @ w[:2] + w[2]) * d["sc"] for d in te]; pred["gh"] = [d["gh"] for d in te]; pred["goi"] = [d["goi"] for d in te]; pred["avg"] = [(d["gh"] + d["goi"]) / 2 for d in te]
    if a.mlp:                                               # another learner on the method's inputs (reported, no criterion)
        from sklearn.neural_network import MLPRegressor
        Xa = np.concatenate([d["I"]["method"] for d in tr]); ix = np.random.default_rng(0).choice(len(Xa), size=min(200000, len(Xa)), replace=False); mu, sd = Xa[ix].mean(0), Xa[ix].std(0) + 1e-8
        mm = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=15, random_state=0).fit((Xa[ix] - mu) / sd, np.clip(ytr[ix], -10, 10)); pred["mlp"] = [mm.predict((d["I"]["method"] - mu) / sd) * d["sc"] for d in te]
    for k in KEYS:
        for d, v in zip(te, pred[k]): record(acc, k, d, v)
    seeds = sorted({d["seed"] for d in te}); out[T] = {k: [float(np.mean(v[s])) for s in seeds] for k, v in acc.items()}
    print(f"{T:9s} OPE " + "  ".join(f"{k} {np.mean(out[T]['ope_' + k]):.3f}" for k in KEYS) + f" | RMSE gh {np.mean(out[T]['rmse_gh']):.3f} method {np.mean(out[T]['rmse_method']):.3f}", flush=True)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj
M = lambda pre, k: float(np.mean([np.mean(out[T][pre + k]) for T in TASKS])); rep = {}
for pre, nm in [("ope_", "OPE error"), ("rmse_", "RMSE/s"), ("gain0.02_", "gain/s harm<=.02"), ("gain0.06_", "gain/s harm<=.06")]: print(f"MEAN {nm:17s} " + "  ".join(f"{k} {M(pre, k):.4f}" for k in KEYS))
for b in ["gh", "goi", "avg", "lin", "signed", "base"]:
    d = np.array([np.mean(out[T]["ope_method"]) - np.mean(out[T]["ope_" + b]) for T in TASKS]); p = holm(np.array([stats.ttest_rel(out[T]["ope_method"], out[T]["ope_" + b]).pvalue for T in TASKS]))
    rep[b] = dict(ratio=M("ope_", "method") / M("ope_", b), lower=int((d < 0).sum()), holm_lower=int(((d < 0) & (p < 0.05)).sum()), holm_higher=int(((d > 0) & (p < 0.05)).sum()))
    print(f"method vs {b:6s}: mean ratio {rep[b]['ratio']:.3f}  lower on {rep[b]['lower']}/11  Holm-significantly lower {rep[b]['holm_lower']}  higher {rep[b]['holm_higher']}  | " + " ".join(f"{T[:5]} {x:+.3f}" for T, x in zip(TASKS, d)))
k4 = int(sum(np.mean(out[T]["rmse_method"]) < np.mean(out[T]["rmse_gh"]) for T in TASKS))
K = dict(K1=bool(rep["gh"]["ratio"] <= 0.75 and rep["gh"]["lower"] >= 8 and rep["gh"]["holm_higher"] <= 1), K2=bool(rep[a.k2]["ratio"] <= 0.85 and rep[a.k2]["lower"] >= 7),
         K3=bool(rep["goi"]["ratio"] <= 0.75 and rep["avg"]["ratio"] <= 0.75 and rep["goi"]["lower"] >= 8), K4=bool(k4 >= 9))
print(f"RMSE/s lower than residual reuse on {k4}/11"); print(f"K2 opponent: {a.k2}; main conclusion allowed (K1 and K2): {K['K1'] and K['K2']}"); print("CRITERIA " + "  ".join(f"{k} {'MET' if v else 'NOT MET'}" for k, v in K.items()))
open(os.path.join(ROOT, a.out), "a").write(json.dumps(dict(exp="gain_final4", args=vars(a), per_task=out, vs=rep, rmse_lower=k4, criteria=K)) + "\n")
