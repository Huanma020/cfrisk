"""A119: as scripts/cwm_ab.py, in PHYSICAL INCREMENTS only (space `inc`; see the comment at `spaces`). Generated from cwm_ab.py.
A89 step B: alpha-beta quantities on official CWM predictors (run with the CWM venv on rn05).
usage: python scripts/cwm_ab.py DATASET [ENCODER]   -> results/cwm_ab_inc.jsonl (one line), $CWM_OUTPUTS/ab/DATASET_ENCODER.npz
Query q = (parent, draw, alternative); all alternatives are uniform actions. mu: mean of the three predictor seeds (also per seed).
  r = z_next - mu(a),  c = mu(a') - mu(a),  t = z_cf(a') - mu(a);  estimate mu(a) + alpha r + beta c.
Spaces: feat = encoder features / std of the logged one-step change; phys = benchmark coordinates through the frozen readout
(target = simulator truth, as in the CWM paper), / std of the logged one-step change.
R2_t = 1 - SSE / sum t^2 (the population's state R2); R2_cf = 1 - SSE / Var(y_cf) (the CWM paper's).
Best constants are cross-fitted over two halves of the parents; intervals resample whole parents."""
import json, os, socket, subprocess, sys, time
import numpy as np, torch
from cwm import io, predictor, readout, registry
from cwm.evaluate import load_population
t0 = time.time(); ds = sys.argv[1]; enc = sys.argv[2] if len(sys.argv) > 2 else "dinov2s_cls"; dev = "cuda"; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = registry.dataset(ds); br, desc = load_population(registry.data(d["population"], "population")); N, E, K = br["truth"].shape[:3]
z = io.load(registry.features(d["population"], enc, population=True))["z"].reshape(N, E, 3 + K, -1).float()
assert torch.equal(z[:, 0, :3], z[:, -1, :3]), "prefix features differ between draws"
cmd = torch.tensor(np.concatenate((br["past_actions"], br["actions"][:, :1]), 1)); qa = torch.tensor(br["actions"])
fits = [io.load(registry.OUT / "fits" / f"{ds}_{enc}_h1_s{s}" / "fit.pt") for s in range(3)]
P = torch.stack([predictor.predict(f, z[:, 0, :3], cmd, qa, dev) for f in fits])                       # (3, N, K, d): no dependence on the draw
ro = np.load(registry.data(ds, "rollouts.npz")); zf = io.load(registry.features(ds, enc))["z"].float(); act = ro["actions"].reshape(-1, ro["actions"].shape[-1])
head = io.load(registry.readout(d["readouts"], enc, "state")); co = d["coordinates"]; dec = lambda x: torch.tensor(np.asarray(readout.predict(head, x)), dtype=torch.float32)
sd_f = (zf[:, 1:] - zf[:, :-1]).reshape(-1, zf.shape[-1]).std(0).clamp_min(1e-6); ph = ro["physical"][..., co]; sd_p = torch.tensor((ph[:, 1:] - ph[:, :-1]).reshape(-1, len(co)).std(0), dtype=torch.float32)
rho0 = dec(z[:, 0, 2]) - torch.tensor(br["sources"][:, 2][:, co], dtype=torch.float32)      # readout error of the starting frame (N, d)
# physical increments (A116): prediction = true starting state + read-out predicted change; logged and twin outcomes = simulator truth
spaces = dict(inc=((torch.stack([dec(p) for p in P]) - rho0[None, :, None]) / sd_p, torch.tensor(br["truth"][:, :, 0][..., co], dtype=torch.float32) / sd_p, torch.tensor(br["truth"][:, :, 1:, co], dtype=torch.float32) / sd_p))
# action features, scaled as in scripts/sys_ab.py
asd = act.std(0) + 1e-6; live = act.std(0) > 1e-6; na = int(live.sum()); ref = torch.tensor(act[np.random.default_rng(0).choice(len(act), min(8000, len(act)), replace=False)][:, live] / asd[live], dtype=torch.float32, device=dev)
nn = lambda A: (torch.cdist(torch.tensor(A[..., live].reshape(-1, na) / asd[live], dtype=torch.float32, device=dev), ref).min(1).values.cpu().numpy() / np.sqrt(na)).reshape(A.shape[:-1])
nq = nn(br["actions"]); adist = np.linalg.norm(br["actions"][:, 1:] - br["actions"][:, :1], axis=-1) / np.sqrt(na); W = br["parent_bootstrap_weights"].astype(float)
def grams(mu, obs, ycf, shuffle=None):
    """per query sums; mu (N,K,d), obs (N,E,d), ycf (N,E,K-1,d)."""
    r = (obs - mu[:, None, 0]).to(dev)
    if shuffle == "draw": r = r.roll(1, 1)
    if shuffle == "parent": r = r.roll(1, 0)
    c = (mu[:, 1:] - mu[:, :1]).to(dev)[:, None].expand(N, E, K - 1, -1); t = (ycf - mu[:, None, None, 0]).to(dev); r = r[:, :, None].expand_as(t); s = lambda a, b: (a * b).sum(-1).double().cpu().numpy()
    return dict(rr=s(r, r), cc=s(c, c), rc=s(r, c), rt=s(r, t), ct=s(c, t), tt=s(t, t))
sse = lambda g, a, b: g["tt"] - 2 * a * g["rt"] - 2 * b * g["ct"] + a * a * g["rr"] + b * b * g["cc"] + 2 * a * b * g["rc"]
def best(g, w=None):
    S = {k: (v.sum((1, 2)) if w is None else v.sum((1, 2)) * w).sum() for k, v in g.items()}
    return np.linalg.solve(np.array([[S["rr"], S["rc"]], [S["rc"], S["cc"]]]) + 1e-9 * np.eye(2), np.array([S["rt"], S["ct"]]))
def table(g, ycf):
    v = ((ycf - ycf.mean((0, 1, 2))) ** 2).sum().item(); half = np.random.default_rng(0).permutation(N) % 2; e_c = np.empty_like(g["tt"]); T = g["tt"].sum()
    for h in (0, 1): a_, b_ = best({k: x[half != h] for k, x in g.items()}); e_c[half == h] = sse({k: x[half == h] for k, x in g.items()}, a_, b_)
    est = dict(model=sse(g, 0, 1), reuse=sse(g, 1, 1), copy=sse(g, 1, 0), const_cv=e_c); bs = np.array([best(g, w) for w in W[:200]]); ab = best(g)
    rr_, c_ = est["reuse"].sum((1, 2)), e_c.sum((1, 2)); tp = g["tt"].sum((1, 2)); dl = [(w @ (rr_ - c_)) / (w @ tp) for w in W]
    return dict(alpha=float(ab[0]), beta=float(ab[1]), alpha_ci=np.quantile(bs[:, 0], [.025, .975]).tolist(), beta_ci=np.quantile(bs[:, 1], [.025, .975]).tolist(),
                R2_t={k: float(1 - x.sum() / T) for k, x in est.items()}, R2_cf={k: float(1 - x.sum() / v) for k, x in est.items()}, const_minus_reuse_R2t_ci=np.quantile(dl, [.025, .975]).tolist())
res, dump = {}, dict(adist=adist, nn_q=nq[:, 1:], nn_logged=nq[:, 0], nn_ctx=np.array([np.median(nq[:, 0]), np.quantile(nq[:, 0], .9)]), W=W)
for sp, (p, obs, ycf) in spaces.items():
    m = p.mean(0); g = grams(m, obs, ycf); D = m.shape[-1]; rt = lambda x: np.linalg.norm(x.numpy(), axis=-1) / np.sqrt(D)
    res[sp] = dict(D=D, ens=table(g, ycf), seeds=[table(grams(q, obs, ycf), ycf) for q in p], shuffled_draw=table(grams(m, obs, ycf, "draw"), ycf), shuffled_parent=table(grams(m, obs, ycf, "parent"), ycf))
    dump.update({f"{sp}_{k}": x for k, x in g.items()}); dump[f"{sp}_D"] = D; dump[f"{sp}_ea"] = rt(p[:, :, 0].std(0, correction=0)); dump[f"{sp}_ec"] = rt((p[:, :, 1:] - p[:, :, :1]).std(0, correction=0)); dump[f"{sp}_var"] = ((ycf - ycf.mean((0, 1, 2))) ** 2).sum().item()
os.makedirs(registry.OUT / "ab_inc", exist_ok=True); np.savez_compressed(registry.OUT / "ab_inc" / f"{ds}_{enc}.npz", **dump)
git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
line = dict(exp="cwm_ab_inc", dataset=ds, encoder=enc, N=N, E=E, K=K, held_mse=[f["meta"]["held_mse"] for f in fits], fit_steps=[f["meta"]["selected_step"] for f in fits], res=res, wall_s=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(), host=socket.gethostname(), git=git)
open(os.path.join(ROOT, "results/cwm_ab_inc.jsonl"), "a").write(json.dumps(line) + "\n")
for sp in res:
    for nm in ("ens", "shuffled_draw", "shuffled_parent"):
        q = res[sp][nm]; print(f"{ds:14s} {sp} {nm:15s} a* {q['alpha']:.3f} [{q['alpha_ci'][0]:.3f},{q['alpha_ci'][1]:.3f}] b* {q['beta']:.3f} [{q['beta_ci'][0]:.3f},{q['beta_ci'][1]:.3f}] | R2_t " + " ".join(f"{k} {v:.3f}" for k, v in q["R2_t"].items()) + " | R2_cf " + " ".join(f"{k} {v:.3f}" for k, v in q["R2_cf"].items()))
