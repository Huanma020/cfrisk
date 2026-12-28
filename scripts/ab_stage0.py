"""Stage 0 (existing data): alpha-beta transport diagnostics. Y(a') - mu(z,a) ~ alpha r + beta c, standardised coordinates.
Per file (task, seed, family), pooled over queries and active coordinates:
  (alpha*, beta*) least squares; R2 (1 - SSE/SST of the target t) of: rr (1,1), oi (0,1), best no-outcome constant (0, beta0*),
  best pair (alpha*, beta*); counterfactual added value = R2(alpha*,beta*) - R2(0,beta0*); shuffled control: alpha* after
  permuting r across queries.
Gain level, leave-one-task-out global constants (two numbers fitted on the pooled source files, per family mix as is):
  OPE error and RMSE/s of the gain computed from the state prediction base + (alpha r + beta c) sd_d.
Appends results/ab_stage0.jsonl."""
import json, os, sys, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AB = "/var/tmp/cfrisk/ab"; FAMS = ["support", "local", "uniform", "flip"]; rng = np.random.default_rng(0)
files = sorted(glob.glob(f"{AB}/*.npz")); rows = []; G = {}
def gains(z, f, al, be):
    cost = lambda s: np.linalg.norm((s - z["goal"]) / z["sdo"], axis=1); cy = cost(z["y"])
    pred = z["base"] + (al * z["r"] + be * z[f"c_{f}"]) * z["sd_d"]; return cy - cost(pred), cy - cost(z[f"ycf_{f}"])
for p in files:
    z = dict(np.load(p)); T, s = os.path.basename(p)[:-4].rsplit("_s", 1); m = z["active"]; r = z["r"][:, m].astype(np.float64)
    for f in FAMS:
        c = z[f"c_{f}"][:, m].astype(np.float64); t = z[f"t_{f}"][:, m].astype(np.float64)
        A = np.array([[(r * r).sum(), (r * c).sum()], [(r * c).sum(), (c * c).sum()]]); b = np.array([(r * t).sum(), (c * t).sum()]); sst = (t * t).sum()
        al, be = np.linalg.solve(A + 1e-9 * np.eye(2), b); be0 = b[1] / A[1, 1]; sse = lambda a_, b_: ((t - a_ * r - b_ * c) ** 2).sum()
        rs = r[rng.permutation(len(r))]; As = np.array([[(rs * rs).sum(), (rs * c).sum()], [(rs * c).sum(), (c * c).sum()]]); als = np.linalg.solve(As + 1e-9 * np.eye(2), np.array([(rs * t).sum(), b[1]]))[0]
        # median-based (robust) version of the same fit on per-query projections, to see whether a few queries dominate
        g_rr, g = gains(z, f, 1, 1); g_oi, _ = gains(z, f, 0, 1)
        rows.append(dict(task=T, seed=int(s), fam=f, alpha=float(al), beta=float(be), beta0=float(be0), alpha_shuf=float(als), r2_rr=float(1 - sse(1, 1) / sst), r2_oi=float(1 - sse(0, 1) / sst), r2_b0=float(1 - sse(0, be0) / sst),
                         r2_ab=float(1 - sse(al, be) / sst), var_r=float((r * r).mean()), var_c=float((c * c).mean()), var_t=float(sst / t.size), ope_rr=float(abs(g_rr.mean() - g.mean())), ope_oi=float(abs(g_oi.mean() - g.mean())), sc=float(g_rr.std() + 1e-9)))
        G[(T, int(s), f)] = (A, b)
tasks = sorted({x["task"] for x in rows}); fam_of = lambda T: "mw" if T.startswith("mw_") else ("rm" if T in ("can", "lift", "square", "tool_hang") else "ms")
print(f"{'task':28s} fam      alpha*  beta*  beta0* a_shuf | R2 rr    oi     b0     ab   | CF added value")
for grp in ["rm", "ms", "mw"]:
    for f in FAMS:
        x = [q for q in rows if fam_of(q["task"]) == grp and q["fam"] == f]
        if x: print(f"{grp:28s} {f:8s} " + " ".join(f"{np.mean([q[k] for q in x]):6.3f}" for k in ["alpha", "beta", "beta0", "alpha_shuf"]) + " | " + " ".join(f"{np.mean([q[k] for q in x]):6.3f}" for k in ["r2_rr", "r2_oi", "r2_b0", "r2_ab"]) + f" | {np.mean([q['r2_ab'] - q['r2_b0'] for q in x]):+.4f}")
for T in tasks:
    if T.startswith("mw_"): continue
    for f in FAMS:
        x = [q for q in rows if q["task"] == T and q["fam"] == f]
        print(f"{T:28s} {f:8s} " + " ".join(f"{np.mean([q[k] for q in x]):6.3f}" for k in ["alpha", "beta", "beta0", "alpha_shuf"]) + " | " + " ".join(f"{np.mean([q[k] for q in x]):6.3f}" for k in ["r2_rr", "r2_oi", "r2_b0", "r2_ab"]) + f" | {np.mean([q['r2_ab'] - q['r2_b0'] for q in x]):+.4f}")
# leave-one-task-out global constants, gain level (within family group; seeds 0-4 sources, 5-9 targets where available, else all seeds)
res = {}
for T in tasks:
    grp = fam_of(T); src = [k for k in G if fam_of(k[0]) == grp and k[0] != T]
    if not src: continue
    A = sum(G[k][0] / np.trace(G[k][0]) for k in src); b = sum(G[k][1] / np.trace(G[k][0]) for k in src); al, be = np.linalg.solve(A, b); be0 = b[1] / A[1, 1]; o = {k: [] for k in ["rr", "oi", "const2", "const_b", "rm_rr", "rm_c2", "rm_cb"]}
    for p in [p for p in files if os.path.basename(p).rsplit("_s", 1)[0] == T]:
        z = dict(np.load(p))
        for f in FAMS:
            grr, g = gains(z, f, 1, 1); goi, _ = gains(z, f, 0, 1); g2, _ = gains(z, f, al, be); gb, _ = gains(z, f, 0, be0); sc = grr.std() + 1e-9
            for k, e in [("rr", grr), ("oi", goi), ("const2", g2), ("const_b", gb)]: o[k].append(abs(e.mean() - g.mean()))
            for k, e in [("rm_rr", grr), ("rm_c2", g2), ("rm_cb", gb)]: o[k].append(np.sqrt(np.mean((e - g) ** 2)) / sc)
    res[T] = dict(alpha=float(al), beta=float(be), beta0=float(be0), **{k: float(np.mean(v)) for k, v in o.items()})
for grp in ["rm", "ms", "mw"]:
    x = [res[T] for T in res if fam_of(T) == grp]
    if x: print(f"LOTO global constants [{grp}] n={len(x)}: alpha {np.mean([q['alpha'] for q in x]):.3f} beta {np.mean([q['beta'] for q in x]):.3f} | OPE rr {np.mean([q['rr'] for q in x]):.4f} oi {np.mean([q['oi'] for q in x]):.4f} two-const {np.mean([q['const2'] for q in x]):.4f} beta-only {np.mean([q['const_b'] for q in x]):.4f} | RMSE/s rr {np.mean([q['rm_rr'] for q in x]):.3f} two-const {np.mean([q['rm_c2'] for q in x]):.3f} beta-only {np.mean([q['rm_cb'] for q in x]):.3f}")
open(os.path.join(ROOT, "results/ab_stage0.jsonl"), "a").write(json.dumps(dict(exp="ab_stage0", rows=rows, loto_const=res)) + "\n")
