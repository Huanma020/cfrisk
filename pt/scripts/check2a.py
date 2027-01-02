"""Check 2a (no training): how much action-effect signal do the logs themselves carry through pairs of transitions with
nearby states and different actions?  usage: python pt/scripts/check2a.py SLICE NSLICES   (CWM venv, rn03, one GPU)
Per development system: pool = logged transitions of the training episodes; queries = the 2000 twin events x 4 families.
States are matched on the frozen DINOv2-S features only (per-dimension standardised, / sqrt(d)); the simulator state is used
only for the outcome and for an oracle matching that shows the ceiling of pairing.  Outcome: simulator coordinates, H-step
increment in units of sd_d (ab_phys dump); true effect = (y_cf - y_logged) / sd_d; model effect = c of the ab_phys dump.
Counts: tau_s = median feature distance between consecutive frames of an episode; a pair of logged transitions of
different episodes is "near, different action" when the state distance < tau_s and the rms action distance > 0.3 sd.
Log-only effect estimates for a query (z, a, a'), K nearest logged states (K = 50 primary; 10 and 200 reported):
  pair   : the neighbour whose action is closest to a'; its increment minus the query's own increment
  pair2  : that neighbour's increment minus the increment of the neighbour whose action is closest to a
  loclin : ridge regression (lambda 1) of increment on the action among the K neighbours, times (a' - a)
  glin   : the same regression on all logged transitions (no state matching)
Decision rule written before the run: 2a passes if `pair` or `loclin` (K = 50, feature matching) has a higher median
per-system correlation with the true effect than the model on the expert-like ('low') systems, and is higher on more than
half of them.  -> pt/results/check2a.jsonl"""
import json, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); B = os.environ.get("SYSIMG", "/scratch/hmn2q_cfrisk/sysimg240"); FAMS = ("support", "local", "uniform", "flip"); dev = "cuda"; KS = (10, 50, 200)
SL, NS = int(sys.argv[1]), int(sys.argv[2]); SP = [s for k, s in enumerate(json.load(open(f"{ROOT}/data/systems_img.json"))) if k % NS == SL]; OUT = f"{ROOT}/pt/results/check2a.part{SL}.jsonl"
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()
def corr(a, b): a, b = a.flatten().double(), b.flatten().double(); return float(torch.corrcoef(torch.stack((a, b)))[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
def r2(p, t): return float(1 - ((t - p) ** 2).sum() / (t ** 2).sum())
for s in SP:
    sid = s["id"]
    if sid in done or not os.path.exists(f"{B}/ab_phys/{sid}.npz"): continue
    D = dict(np.load(f"{B}/data/{sid}/meta.npz")); F = torch.load(f"{B}/feat/{sid}.pt"); Z = F["z"].float().to(dev); d = Z.shape[-1]; H = s["H"]; ab = np.load(f"{B}/ab_phys/{sid}.npz"); act_ = np.load(f"{B}/fits/{sid}/readout.pt", allow_pickle=True) if False else None
    demo, tt = torch.tensor(D["demo"]).to(dev), torch.tensor(D["t"]).to(dev); tr = torch.tensor(~D["is_test"]).to(dev); ev = torch.tensor(D["ev"]).to(dev); assert bool(torch.tensor(D["is_test"])[D["ev"]].all())
    inc_all = D["nxt"] - D["obs"]; active = inc_all[~D["is_test"]].std(0) > 1e-6; sd = torch.tensor(ab["sd_d"]).float().to(dev); assert int(active.sum()) == len(ab["sd_d"])
    inc = torch.tensor(inc_all[:, active]).float().to(dev) / sd; z0 = Z[demo, tt]; zsd = z0[tr].std(0).clamp_min(1e-4); zn = z0 / zsd / d ** .5
    A = torch.tensor(D["act"]).float().to(dev); asd = A[tr].std(0); ua = asd > 1e-5; A = A[:, ua] / asd[ua]; na = int(ua.sum())            # actions in sd units
    tre = torch.unique(demo[tr]); st = (Z[tre, 1:] - Z[tre, :-1]) / zsd / d ** .5; tau = float(st.norm(dim=-1).median())
    ob = torch.tensor(D["obs"]).float().to(dev); osd = ob[tr].std(0); uo = osd > 1e-6; on = ob[:, uo] / osd[uo] / int(uo.sum()) ** .5; tau_o = float(((torch.tensor(D["state"]).float().to(dev)[tre][:, 1:] - torch.tensor(D["state"]).float().to(dev)[tre][:, :-1])[..., uo] / osd[uo] / int(uo.sum()) ** .5).norm(dim=-1).median()) if D["state"].shape[-1] == ob.shape[-1] else float("nan")
    P = torch.where(tr)[0]; zp, ap, ip, dp, op = zn[P], A[P], inc[P], demo[P], on[P]
    # counts of near-state, different-action pairs among the logged transitions
    g = torch.Generator(device="cpu").manual_seed(0); smp = torch.randperm(len(P), generator=g)[:3000].to(dev); Ds = torch.cdist(zp[smp], zp); Da = torch.cdist(ap[smp], ap) / na ** .5; other = dp[smp][:, None] != dp[None]
    near = (Ds < tau) & other; part = near & (Da > .3); cnt = dict(tau=tau, near_share=float(near.any(1).float().mean()), pair_share=float(part.any(1).float().mean()), pair_median=float(part.sum(1).float().median()), near_median=float(near.sum(1).float().median()), near_adist=float(Da[near].median()) if near.any() else float("nan"), any_adist=float(Da[other][:: 997].median()))
    del Ds, Da, other, near, part
    qz, qo, qa, qi = zn[ev], on[ev], A[ev], inc[ev]; XtX = ap.T @ ap / len(ap) - ap.mean(0)[:, None] * ap.mean(0)[None]; Bg = torch.linalg.solve(XtX * len(ap) + torch.eye(na, device=dev), (ap - ap.mean(0)).T @ (ip - ip.mean(0)))
    top = {"feat": torch.cdist(qz, zp).topk(max(KS), largest=False), "oracle": torch.cdist(qo, op).topk(max(KS), largest=False)}; rec = dict(id=sid, beh=s["behaviour"], H=H, dist=s["disturbance"], task=s["task"], n_pool=len(P), na=na, counts=cnt, nn_dist={m: float(top[m].values[:, 0].median()) for m in top}, tau_o=tau_o, fam={}); est = {}; TR, CM = [], []
    for f in FAMS:
        a2 = torch.tensor(D[f"{f}_ap"]).float().to(dev)[:, ua] / asd[ua]; true = torch.tensor(D[f"{f}_y_cf"][:, active]).float().to(dev) / sd - torch.tensor(D["nxt"][D["ev"]][:, active]).float().to(dev) / sd; c = torch.tensor(ab[f"c_{f}"].astype(np.float32)).to(dev); TR.append(true); CM.append(c)
        E = dict(model=c, glin=(a2 - qa) @ Bg); fr = dict(adist=float((a2 - qa).norm(dim=1).median() / na ** .5))
        for m in top:
            for K in KS:
                I = top[m].indices[:, :K]; an, yn = ap[I], ip[I]; d2 = (an - a2[:, None]).norm(dim=-1); j2 = d2.argmin(1); d1 = (an - qa[:, None]).norm(dim=-1); j1 = d1.argmin(1); ar = torch.arange(len(I), device=dev)
                E[f"pair_{m}{K}"] = yn[ar, j2] - qi; E[f"pair2_{m}{K}"] = yn[ar, j2] - yn[ar, j1]; fr[f"match_{m}{K}"] = float(d2[ar, j2].median() / na ** .5)
                Xc, Yc = an - an.mean(1, keepdim=True), yn - yn.mean(1, keepdim=True); Bl = torch.linalg.solve(Xc.transpose(1, 2) @ Xc + torch.eye(na, device=dev), Xc.transpose(1, 2) @ Yc); E[f"loclin_{m}{K}"] = ((a2 - qa)[:, None] @ Bl)[:, 0]
        for k, v in E.items(): fr[k] = [corr(v, true), r2(v, true)]; est.setdefault(k, []).append(v)
        rec["fam"][f] = fr
    TRc = torch.cat(TR); rec["all"] = {k: [corr(torch.cat(v), TRc), r2(torch.cat(v), TRc)] for k, v in est.items()}; rec["chk"] = float((torch.tensor((ab["t_support"].astype(np.float32) - ab["r"].astype(np.float32))).to(dev) - TR[0]).abs().max())
    open(OUT, "a").write(json.dumps(rec) + "\n"); print(sid, s["behaviour"], H, "pairs %.2f" % cnt["pair_share"], "model %.3f pair %.3f loclin %.3f oracle %.3f/%.3f" % tuple(rec["all"][k][0] for k in ("model", "pair_feat50", "loclin_feat50", "pair_oracle50", "loclin_oracle50")), "chk %.3f" % rec["chk"], flush=True)
