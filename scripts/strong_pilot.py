"""A113 pilot: can the image predictor's action effect be strengthened with log-only changes of the recipe?
usage: python scripts/strong_pilot.py ID [ID ...]   (CWM venv, rn03: features, logs and the stored readout of sysimg240)
One seed per variant, same data, split, steps and checkpoint selection (held-out factual loss) as scripts/sysimg_ab.py:
  off      official recipe (width 1024 x 2, weight decay 0.3)
  wd01     weight decay 0.01
  lin      ridge-linear map of (features, action block) -> displacement fitted in closed form on the training rows; the
           official network is trained on what the linear map leaves
  lin_wd01 both
Twins are used only for scoring (readout coordinates, twin frame through the stored readout).  -> results/strong_pilot.jsonl"""
import json, os, shutil, sys, time
import numpy as np, torch
from cwm import predictor, train
import stable_pretraining as spt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = os.environ.get("SYSIMG_IN", "/scratch/hmn2q_cfrisk/sysimg240"); TMP = os.environ.get("PILOT_TMP", "/dev/shm/hmn2q_pilot"); FAMS = ("support", "local", "uniform", "flip"); dev = "cuda"; HID = [1024, 1024]
VAR = dict(off=(.3, False), wd01=(.01, False), lin=(.3, True), lin_wd01=(.01, True)); SPEC = {s["id"]: s for s in json.load(open(f"{ROOT}/data/systems_img.json"))}; STEPS = int(os.environ.get("STEPS", 20000))
for sid in sys.argv[1:]:
    spec = SPEC[sid]; H = spec["H"]; D = dict(np.load(f"{S}/data/{sid}/meta.npz")); F = torch.load(f"{S}/feat/{sid}.pt"); Z = F["z"].float(); demo, tt = torch.tensor(D["demo"]), torch.tensor(D["t"]); z0, z1 = Z[demo, tt], Z[demo, tt + H]; act = torch.tensor(D["act"]).float(); N, d = z0.shape
    tr_d = np.unique(D["demo"][~D["is_test"]]); val_d = set(np.random.default_rng(spec["seed"]).permutation(tr_d)[: max(1, len(tr_d) // 10)].tolist()); is_val = torch.tensor(np.isin(D["demo"], list(val_d))); is_tr = torch.tensor(~D["is_test"]) & ~is_val; rows, held = torch.where(is_tr)[0], torch.where(is_val)[0]
    ctx = torch.cat((z0, act), -1); cm, cs = ctx[rows].mean(0), ctx[rows].std(0).clamp_min(1e-4); ctxn = (ctx - cm) / cs; scale = (z1[rows] - z0[rows]).std(0).square().mean().sqrt().clamp_min(1e-4); Y = (z1 - z0) / scale
    hidx = torch.arange(1, N + 1)[:, None]; inputs = torch.cat((hidx.float(), ctxn[:, d:]), -1); bank = torch.cat((torch.zeros_like(ctxn[:1]), ctxn))
    X1 = torch.cat((ctxn, torch.ones(N, 1)), -1).double(); W = torch.linalg.solve(X1[rows].T @ X1[rows] + torch.eye(X1.shape[1], dtype=torch.double), X1[rows].T @ Y[rows].double()).float(); lin_all = X1.float() @ W
    ev = D["ev"]; ze, z1e, ae = z0[ev], z1[ev], act[ev]; qa = torch.stack([ae] + [torch.tensor(D[f"{f}_ap"]).float() for f in FAMS], 1); a_ = (qa - cm[d:]) / cs[d:]; nq = len(ev)
    linq = (torch.cat((ctxn[ev, :d][:, None].expand(nq, 5, d), a_, torch.ones(nq, 5, 1)), -1) @ W)                   # (n, 5, d)
    RO = torch.load(f"{S}/fits/{sid}/readout.pt", weights_only=False); pa = int(RO["active"].sum()); ro = spt.backbone.MLP(d, [1024, 1024, 1024, pa]); ro.load_state_dict(RO["state_dict"]); ro.eval(); dec = lambda x: (ro((x.reshape(-1, d) - RO["xm"]) / RO["xs"]) * RO["ys"] + RO["ym"]).reshape(*x.shape[:-1], pa)
    inc = (D["nxt"] - D["obs"])[is_tr.numpy()]; sd = torch.tensor(inc[:, RO["active"]].std(0)).float()
    with torch.no_grad(): b0, yn = dec(ze), dec(z1e); ycf = [dec(F[f"cf_{f}"].float()) for f in FAMS]
    q = lambda x: (x - (b0 if x.dim() == 2 else b0[:, None])) / sd; yi = q(yn); TI = torch.stack([q(y) for y in ycf], 1); TE = TI - yi[:, None]                       # twin increments and true effects (n, 4, D)
    def score(P):      # P (n, 5, d) predicted features
        with torch.no_grad(): Pp = dec(P)
        mu = q(Pp[:, 0]); C = q(Pp[:, 1:]) - mu[:, None]; r = (yi - mu)[:, None]; t = TI - mu[:, None]; rr = r.expand_as(C); G = torch.tensor([[(rr * rr).sum(), (rr * C).sum()], [(rr * C).sum(), (C * C).sum()]]); th = torch.linalg.solve(G, torch.tensor([(rr * t).sum(), (C * t).sum()]))
        e = lambda al, be: float(1 - ((t - al * r - be * C) ** 2).sum() / (t * t).sum()); n2 = float((TI ** 2).sum())
        return dict(eff_corr=float(torch.corrcoef(torch.stack((C.flatten(), TE.flatten())))[0, 1]), eff_r2=float(1 - ((TE - C) ** 2).sum() / (TE ** 2).sum()), eff_slope=float((TE * C).sum() / (C * C).sum()), model=e(0, 1), reuse=e(1, 1), best=e(float(th[0]), float(th[1])), alpha=float(th[0]), beta=float(th[1]),
                    model_inc=float(1 - ((TI - mu[:, None] - C) ** 2).sum() / n2), reuse_inc=float(1 - ((TE - C) ** 2).sum() / n2), fact_r2=float(1 - ((yi - mu) ** 2).sum() / (yi ** 2).sum()))
    rec = dict(id=sid, beh=spec["behaviour"], H=H, var={}); rec["var"]["linonly"] = dict(score(ze[:, None] + scale * linq), val=float(((lin_all[held] - Y[held]) ** 2).mean()))
    for name, (wd, use_lin) in VAR.items():
        t0 = time.time(); torch.manual_seed(0); m = predictor.HistoryPredictor(d, act.shape[1], HID, 1, bank).to(dev); out = f"{TMP}/{sid}_{name}"; shutil.rmtree(out, ignore_errors=True)
        run = train.fit(m, inputs, Y - lin_all if use_lin else Y, rows=rows, held=held, steps=STEPS, batch_size=256, lr=3e-4, weight_decay=wd, seed=0, out=out, device=dev, validation_interval=100, shuffle_validation=True); shutil.rmtree(out, ignore_errors=True)
        m.eval(); x = torch.cat((hidx[ev].float()[:, None].expand(nq, 5, -1), a_), -1).reshape(nq * 5, -1)
        with torch.no_grad(): o = torch.cat([m(b.to(dev)).cpu() for b in x.split(512)]).reshape(nq, 5, d)
        rec["var"][name] = dict(score(ze[:, None] + scale * (o + (linq if use_lin else 0))), val=float(run["validation_loss"]), step=int(run["selected_step"]), sec=time.time() - t0); m.cpu(); del m
        print(sid, spec["behaviour"], H, name, {k: round(v, 3) for k, v in rec["var"][name].items()}, flush=True)
    open(f"{ROOT}/results/strong_pilot.jsonl", "a").write(json.dumps(rec) + "\n")
