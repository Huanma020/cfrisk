"""A109 (development, post hoc): a coverage check for the prior.  A target system's signature is the median over all its
queries of the six scale inputs (log n_c, log n_r, log e_c, log e_a, log e_c/n_c, log n_r/n_c): factual logs and model only.
If any of the six lies outside the [min, max] of the source systems' signatures, the prior abstains and residual reuse (1, 1)
is used for that system.  No threshold is tuned.  Reported: how often the check fires and the score with it
  (a) development systems, five task folds and leave-one-value-out over H, behaviour, disturbance (sources = the split's sources);
  (b) transfer sets (ManiSkill, DINOv2-B, MAE, SigLIP 2; prior and scores of results/pop_transfer.jsonl; range from the
      development systems outside the target's task fold);
  (c) the CWM benchmark dumps (prior of all 340 systems, results/cwm_prior_img.jsonl name img340_ctx).
env SYSIMG.  -> results/sysimg_gate.json"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); DEV = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); os.environ["SYSIMG"] = DEV; os.environ["SYSCTX"] = "1"
import sysimg_main as sm
FAMS = ("support", "local", "uniform", "flip"); sig = lambda ns, i: np.nanmedian(np.concatenate([ns["ALL"][i]["fam"][f]["X"][:, :6] for f in FAMS]), 0)
nd = sm.pop(DEV, "data/systems_img.json", "ab_physd"); dev = list(nd["ids"]); SP = nd["SP"]; SD = {i: sig(nd, i) for i in dev}; OUT = {}
def outside(s, src): A = np.stack([SD[i] for i in src]); return bool(((s < A.min(0)) | (s > A.max(0))).any())
def summ(name, P, flag, tasks=None):      # P: id -> dict(rr, full, gconst, oracle)
    T = sorted(P); rr = np.array([P[i]["rr"] for i in T]); fu = np.array([P[i]["full"] for i in T]); fl = np.array([flag[i] for i in T]); gt = np.where(fl, rr, fu)
    o = dict(n=len(T), fired=int(fl.sum()), reuse=float(np.median(rr)), prior=float(np.median(fu)), gated=float(np.median(gt)), prior_above=int((fu > rr).sum()), gated_above=int((gt > rr).sum()), gated_below=int((gt < rr).sum()), prior_below=int((fu < rr).sum()),
             fired_prior_minus_reuse=float(np.median((fu - rr)[fl])) if fl.any() else None, fired_prior_above=int(((fu > rr) & fl).sum()), worst_prior=float((fu - rr).min()), worst_gated=float((gt - rr).min()))
    OUT[name] = o; print(f"{name:26s} n={o['n']:3d} fired {o['fired']:3d} | reuse {o['reuse']:.3f} prior {o['prior']:.3f} gated {o['gated']:.3f} | above reuse: prior {o['prior_above']} gated {o['gated_above']}; below: prior {o['prior_below']} gated {o['gated_below']} | on fired: prior-reuse {o['fired_prior_minus_reuse']} ({o['fired_prior_above']} above) | worst loss prior {o['worst_prior']:+.3f} gated {o['worst_gated']:+.3f}", flush=True)
tk = sorted({SP[i]["task"] for i in dev}); perm = np.random.default_rng(5).permutation(len(tk)); FOLD = {tk[perm[k]]: k % 5 for k in range(len(tk))}
splits = [("taskfold", v, [i for i in dev if FOLD[SP[i]["task"]] == v]) for v in range(5)] + [(ax, v, [i for i in dev if SP[i][ax] == v]) for ax in ("H", "behaviour", "disturbance") for v in sorted({SP[i][ax] for i in dev}, key=str)]
ACC = {}
for ax, v, tgt in splits:
    src = [i for i in dev if i not in set(tgt)]; F = sm.fit_all(nd, src); P = {i: nd["one"](i, F[:5]) for i in tgt}; fl = {i: outside(SD[i], src) for i in tgt}
    if ax == "taskfold": ACC.setdefault("P", {}).update(P); ACC.setdefault("fl", {}).update(fl)
    else: summ(f"leave {ax}={v}", P, fl)
summ("unseen tasks (five folds)", ACC["P"], ACC["fl"])
PT = {(r["name"], r["version"]): r for r in map(json.loads, open(f"{ROOT}/results/pop_transfer.jsonl"))}
for nm, key, base, f in (("ManiSkill", None, "/var/tmp/cfrisk/msimg", "data/systems_msimg.json"), ("DINOv2-B", "dinov2b", "/var/tmp/cfrisk/encb", "data/systems_img_enc.json"), ("MAE", "enc_mae", "/var/tmp/cfrisk/encmae", "data/systems_img_enc2.json"), ("SigLIP 2", "enc_siglip2", "/var/tmp/cfrisk/encmae_siglipb_global", "data/systems_img_enc2.json")):
    nt = sm.pop(base, f, "ab_physd"); P = PT[(key, "physd")]["per_sys"] if key else [r for r in map(json.loads, open(f"{ROOT}/results/msimg_eval.jsonl")) if r["version"] == "physd" and r["train"] == "cross"][-1]["per_sys"]
    fl = {i: outside(sig(nt, i), [j for j in dev if FOLD[SP[j]["task"]] != FOLD.get(nt["SP"][i]["task"], -1)]) for i in P}; summ(nm, P, fl)
B = {r["dump"]: r for r in map(json.loads, open(f"{ROOT}/results/cwm_prior_img.jsonl")) if r.get("name") == "img340_ctx" and r["space"] == "phys"}; OUT["benchmarks"] = {}; A = np.stack([SD[i] for i in dev]); names = ["nc", "nr", "ec", "ea", "ec/nc", "nr/nc"]
for p in sorted(glob.glob(os.path.expanduser("~/cfrisk_data/cwm/ab/*_dinov2s_cls.npz"))):
    z = dict(np.load(p)); N, E, K1 = z["feat_tt"].shape; bc = lambda x: np.broadcast_to(x, (N, E, K1)).reshape(-1); g = {k: z[f"phys_{k}"].reshape(-1) for k in ("rr", "cc")}; D = float(z["phys_D"]); nr, nc = np.sqrt(g["rr"] / D) + 1e-9, np.sqrt(g["cc"] / D) + 1e-9; ea, ec = bc(z["phys_ea"][:, None, None]) + 1e-9, bc(z["phys_ec"][:, None]) + 1e-9
    s = np.nanmedian(np.stack([np.log(nc), np.log(nr), np.log(ec), np.log(ea), np.log(ec / nc), np.log(nr / nc)], 1), 0); o = (s < A.min(0)) | (s > A.max(0)); d = os.path.basename(p)[:-4]; r = B.get(d)
    OUT["benchmarks"][d] = dict(fired=bool(o.any()), which=[names[j] for j in np.where(o)[0]], reuse=r and r["R2_t"]["reuse"], prior=r and r["R2_t"]["prior"]); print(f"benchmark {d:28s} fired {bool(o.any())} {[names[j] for j in np.where(o)[0]]} ec/nc {s[4]:+.2f} (source min {A[:,4].min():+.2f})", "" if not r else f"reuse {r['R2_t']['reuse']:.3f} prior {r['R2_t']['prior']:.3f}", flush=True)
json.dump(OUT, open(f"{ROOT}/results/sysimg_gate.json", "w"), indent=1)
