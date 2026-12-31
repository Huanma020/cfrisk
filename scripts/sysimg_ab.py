"""A89 step D: per image system, CWM's predictor on frozen DINOv2-S features and the alpha-beta quantities in the format
of scripts/sys_ab.py (so the population scripts run unchanged). CWM venv, rn05.  usage: python scripts/sysimg_ab.py ID
Model: cwm.predictor.HistoryPredictor (one frame, final recipe: width 1024 x 2, weight decay 0.3, 20,000 steps, batch 256,
lr 3e-4), trained with cwm.train.fit on the transitions z_t -> z_{t+H} of the training episodes under the logged action
chunk; three seeds = the ensemble. Checkpoint selection on 10% of the training episodes (whole episodes).
Spaces: `feat` (384 features, increments / per-dimension std of the logged H-step increment; target = features of the
rendered twin outcome) and `phys` (18 simulator coordinates through an MLP readout fitted on training frames; target =
simulator state of the twin, as in CWM) and `physd` (same coordinates, target = readout of the twin frame, so that the
readout error of the outcome is common to both branches). Output /var/tmp/cfrisk/sysimg/{ab_feat,ab_phys}/ID.npz, results/sysimg_ab.jsonl."""
import json, os, socket, subprocess, sys, time
import numpy as np, torch
import stable_pretraining as spt
from cwm import predictor, train
t0 = time.time(); sid = sys.argv[1]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SI = os.environ.get("SYSIMG_IN", "/var/tmp/cfrisk/sysimg"); S = os.environ.get("SYSIMG_OUT", SI); HIST = int(os.environ.get("HIST", 1)); HID = [int(os.environ.get("HID", 1024))] * 2; WD = float(os.environ.get("WD", .3)); TAG = os.environ.get("TAG", ""); FAMS = ("support", "local", "uniform", "flip"); dev = "cuda"
REDUMP = os.environ.get("REDUMP") == "1"      # recompute the dumps from the stored fits and readout (no training, no claim)
if not REDUMP and os.path.exists(f"{S}/ab_phys/{sid}.npz"): print("exists", sid); sys.exit(0)
if REDUMP and not (os.path.exists(f"{S}/fits/{sid}/fits.pt") and os.path.exists(f"{S}/fits/{sid}/readout.pt")): print("no fits", sid); sys.exit(0)
CL = f"{ROOT}/logs/sysimg/claim{TAG}/{sid}"; os.makedirs(os.path.dirname(CL), exist_ok=True)      # one worker per system across nodes (shared home); a claim older than 90 min is stale
try:
    if not REDUMP: os.mkdir(CL)
except FileExistsError:
    if time.time() - os.path.getmtime(CL) < 5400 and os.environ.get("FORCE") != "1": print("claimed elsewhere", sid); sys.exit(0)
    os.utime(CL)
if not REDUMP: open(f"{CL}/host", "w").write(socket.gethostname())
spec = {s["id"]: s for s in json.load(open(f"{ROOT}/{os.environ.get('IMGFILE', 'data/systems_img.json')}"))}[sid]; H = spec["H"]; D = dict(np.load(f"{SI}/data/{sid}/meta.npz")); F = torch.load(f"{SI}/feat/{sid}.pt")
Z = F["z"].float(); demo, tt = torch.tensor(D["demo"]), torch.tensor(D["t"]); z0, z1 = Z[demo, tt], Z[demo, tt + H]; act = torch.tensor(D["act"]).float(); N, d = z0.shape
tr_d = np.unique(D["demo"][~D["is_test"]]); val_d = set(np.random.default_rng(spec["seed"]).permutation(tr_d)[: max(1, len(tr_d) // 10)].tolist())
is_val = torch.tensor(np.isin(D["demo"], list(val_d))); is_tr = torch.tensor(~D["is_test"]) & ~is_val; rows, held = torch.where(is_tr)[0], torch.where(is_val)[0]
ctx = torch.cat((z0, act), -1); cm, cs = ctx[rows].mean(0), ctx[rows].std(0).clamp_min(1e-4); ctxn = (ctx - cm) / cs; scale = (z1[rows] - z0[rows]).std(0).square().mean().sqrt().clamp_min(1e-4)
# A94: HIST > 1 = the last HIST consecutive (frame, action block) tokens of the same episode (0 = padding), as cwm.predictor.history_indices
_j = torch.arange(HIST - 1, -1, -1); hidx = torch.where((tt[:, None] - _j) >= 0, torch.arange(1, N + 1)[:, None] - _j, 0); assert HIST == 1 or bool((demo[(hidx - 1).clamp_min(0)] == demo[:, None])[hidx > 0].all())
inputs = torch.cat((hidx.float(), ctxn[:, d:]), -1); bank = torch.cat((torch.zeros_like(ctxn[:1]), ctxn)); fits, held_mse = [], []
for seed in ([] if REDUMP else range(3)):
    torch.manual_seed(seed); m = predictor.HistoryPredictor(d, act.shape[1], HID, HIST, bank).to(dev)
    run = train.fit(m, inputs, (z1 - z0) / scale, rows=rows, held=held, steps=int(os.environ.get("STEPS", 20000)), batch_size=256, lr=3e-4, weight_decay=WD, seed=seed, out=f"{S}/fits/{sid}/s{seed}", device=dev, validation_interval=100, shuffle_validation=True)
    held_mse.append(run["validation_loss"] * float(scale.square())); m.cpu()
    fits.append(dict(meta=dict(history=HIST, hidden=HID, seed=seed, selected_step=run["selected_step"]), cm=cm, cs=cs, scale=scale, predictor=m.state_dict()))
if REDUMP: fits = torch.load(f"{S}/fits/{sid}/fits.pt", weights_only=False)["fits"]; held_mse = None
elif os.environ.get("SAVEFIT", "1") == "1": torch.save(dict(fits=fits, spec=spec), f"{S}/fits/{sid}/fits.pt")
ev = D["ev"]; ze = F["cf_fact0"].float() if "cf_fact0" in F else z0[ev]; z1e = F["cf_fact1"].float() if "cf_fact1" in F else z1[ev]; ae = act[ev]; qa = torch.stack([ae] + [torch.tensor(D[f"{f}_ap"]).float() for f in FAMS], 1)           # (n, 5, a): logged action, then the four alternatives
def predict_h(f):      # as cwm.predictor.predict, with the episode history of each query taken from the bank of logged tokens
    mm = predictor.HistoryPredictor(d, act.shape[1], HID, HIST, bank).to(dev).eval(); mm.load_state_dict(f["predictor"]); a_ = (qa - cm[d:]) / cs[d:]
    x = torch.cat((hidx[ev].float()[:, None].expand(len(ev), qa.shape[1], -1), a_), -1).reshape(len(ev) * qa.shape[1], -1)
    with torch.no_grad(): o = torch.cat([mm(b.to(dev)).cpu() for b in x.split(512)])
    return ze[:, None] + f["scale"] * o.reshape(len(ev), qa.shape[1], d)
P = torch.stack([predictor.predict(f, ze[:, None], ae[:, None], qa, dev) if HIST == 1 and os.environ.get("PH") != "1" else predict_h(f) for f in fits])                                              # (3, n, 5, d)
# readout to the simulator coordinates (training frames; selection on the validation episodes)
st = torch.tensor(D["state"]).float(); ep_tr = torch.tensor(sorted(set(tr_d.tolist()) - val_d)); ep_va = torch.tensor(sorted(val_d)); T1 = st.shape[1]
xf, xv, yf, yv = Z[ep_tr].reshape(-1, d), Z[ep_va].reshape(-1, d), st[ep_tr].reshape(-1, st.shape[-1]), st[ep_va].reshape(-1, st.shape[-1]); inc = (D["nxt"] - D["obs"])[is_tr.numpy()]; active = inc.std(0) > 1e-6; pa = int(active.sum())
xm, xs, ym, ys = xf.mean(0), xf.std(0).clamp_min(1e-4), yf[:, active].mean(0), yf[:, active].std(0).clamp_min(1e-6); torch.manual_seed(0); ro = spt.backbone.MLP(d, [1024, 1024, 1024, pa]).to(dev)
if REDUMP: RO = torch.load(f"{S}/fits/{sid}/readout.pt", weights_only=False); ro.load_state_dict(RO["state_dict"]); xm, xs, ym, ys = RO["xm"], RO["xs"], RO["ym"], RO["ys"]; assert (RO["active"] == active).all()
else: train.fit(ro, torch.cat(((xf - xm) / xs, (xv - xm) / xs)), torch.cat(((yf[:, active] - ym) / ys, (yv[:, active] - ym) / ys)), rows=torch.arange(len(xf)), held=torch.arange(len(xf), len(xf) + len(xv)), steps=int(os.environ.get("RSTEPS", 10000)), batch_size=256, lr=3e-4, weight_decay=1e-4, seed=0, out=f"{S}/fits/{sid}/readout", device=dev, validation_interval=500)
ro.cpu().eval(); dec = lambda x: (ro((x.reshape(-1, d) - xm) / xs) * ys + ym).reshape(*x.shape[:-1], pa)
with torch.no_grad(): pv = dec(xv); ro_r2 = (1 - ((pv - yv[:, active]) ** 2).sum(0) / ((yv[:, active] - yv[:, active].mean(0)) ** 2).sum(0)).numpy(); Pp = dec(P); zp = dec(ze); ynp = dec(z1e)
if not REDUMP: torch.save(dict(state_dict=ro.state_dict(), xm=xm, xs=xs, ym=ym, ys=ys, active=active, held_r2=ro_r2), f"{S}/fits/{sid}/readout.pt")
# action coverage features, as in scripts/sys_ab.py
A = D["act"]; trn = is_tr.numpy(); asd = A[trn].std(0) + 1e-6; ref = torch.tensor(A[trn][np.random.default_rng(0).choice(int(trn.sum()), min(8000, int(trn.sum())), replace=False)] / asd, dtype=torch.float32, device=dev)
nnd = lambda A_: (torch.cdist(torch.tensor(A_ / asd, dtype=torch.float32, device=dev), ref).min(1).values.cpu().numpy() / np.sqrt(A_.shape[1])).astype(np.float32)
nl = nnd(A[ev]); names = ["log_calib", "log_mse_fact", "persist", "tail_slope", "tail_r2", "core_slope", "core_r2", "nn_logged_med", "nn_logged_q90"]; ctxv = np.full(9, np.nan, np.float32); ctxv[7:] = np.median(nl), np.quantile(nl, .9)
_last = {}
for _k, _dm in enumerate(D["demo"]): _last[_dm] = _k
GOAL = D["nxt"][[_last[_dm] for _dm in D["demo"][ev]]][:, active]; SDO = D["obs"][~D["is_test"]].std(0)[active] + 1e-8      # A93: for the gain level (cost = distance to the episode's final state, as scripts/sys_ab.py)
def dump(space, sd, base, mu, obs_next, cf):   # mu (3, n, 5, D): predictions; all increments from `base`, in units of sd
    q = lambda x: ((x - base) / sd).numpy(); Pa = np.stack([q(m[:, 0]) for m in mu]); mu_a = Pa.mean(0); Dm = Pa.shape[-1]
    out = dict(r=(q(obs_next) - mu_a).astype(np.float16), active=np.ones(Dm, bool), ens_a=Pa.std(0).astype(np.float16), n_act=A.shape[1], sd_d=sd.numpy(), nn_logged=nl, ctx=ctxv, ctx_names=np.array(names)); res = {}
    for j, f in enumerate(FAMS):
        Pb = np.stack([q(m[:, 1 + j]) for m in mu]); c = Pb.mean(0) - mu_a; t = q(cf[f]) - mu_a; r = q(obs_next) - mu_a
        out.update({f"c_{f}": c.astype(np.float16), f"t_{f}": t.astype(np.float16), f"ens_{f}": (Pb - Pa).std(0).astype(np.float16), f"adist_{f}": np.linalg.norm(D[f"{f}_ap"] - A[ev], axis=1).astype(np.float32), f"nn_{f}": nnd(D[f"{f}_ap"])})
        G = np.array([[(r * r).sum(), (r * c).sum()], [(r * c).sum(), (c * c).sum()]]); th = np.linalg.solve(G + 1e-9 * np.eye(2), [(r * t).sum(), (c * t).sum()]); e = lambda a_, b_: float(1 - ((t - a_ * r - b_ * c) ** 2).sum() / (t * t).sum())
        res[f] = dict(alpha=float(th[0]), beta=float(th[1]), model=e(0, 1), reuse=e(1, 1), best=e(th[0], th[1]))
        if space != "feat": out[f"ycf_{f}"] = cf[f].numpy()
    if space != "feat": out.update(base=(base + torch.tensor(mu_a) * sd).numpy(), y=obs_next.numpy(), goal=GOAL, sdo=SDO)      # A93: outcomes as this space defines them (y = base + r sd; ycf = base + t sd) and the true goal
    os.makedirs(f"{S}/ab_{space}", exist_ok=True); np.savez_compressed(f"{S}/ab_{space}/{sid}.tmp.npz", **out); os.replace(f"{S}/ab_{space}/{sid}.tmp.npz", f"{S}/ab_{space}/{sid}.npz"); return res
sd_f = (z1[rows] - z0[rows]).std(0).clamp_min(1e-6); sd_p = torch.tensor(inc[:, active].std(0)).float(); cfz = {f: F[f"cf_{f}"].float() for f in FAMS}; cfs = {f: torch.tensor(D[f"{f}_y_cf"][:, active]).float() for f in FAMS}
with torch.no_grad(): cfd = {f: dec(cfz[f]) for f in FAMS}
res = dict(feat=dump("feat", sd_f, ze, P, z1e, cfz), phys=dump("phys", sd_p, zp, Pp, ynp, cfs), physd=dump("physd", sd_p, zp, Pp, ynp, cfd))
git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
line = dict(exp="sysimg_ab", hist=HIST, hid=HID[0], wd=WD, tag=TAG, redump=REDUMP, **spec, n_fit=int(len(rows)), n_events=len(ev), held_mse=held_mse, selected_steps=[f["meta"]["selected_step"] for f in fits], readout_r2_median=float(np.median(ro_r2)), readout_r2_min=float(ro_r2.min()), D_phys=pa, res=res, wall_s=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(), host=socket.gethostname(), git=git)
open(f"{ROOT}/results/sysimg_ab{TAG}.jsonl", "a").write(json.dumps(line) + "\n"); print(json.dumps(line), flush=True)
