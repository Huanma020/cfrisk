"""A86: leave-one-engine-out. Populations: 240 Meta-World systems (MuJoCo) and the ManiSkill systems (PhysX) available in
~/cfrisk_data/sysms/ab. Settings (source -> target): mw->ms, ms->mw, ms_task (leave-one-task-out inside ManiSkill),
both->ms_task (Meta-World + other ManiSkill tasks -> held-out ManiSkill task). Per target system, pooled state R2 over the
four families: oi (0,1), rr (1,1), two global constants fitted on the source systems, prior (alpha(x), beta(x)), oracle
constants per family. One JSON line per (setting, system) -> results/sys_xeng.jsonl; medians printed."""
import json, os, sys, glob
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain.py")).read(); exec(src_[:src_.index("def fit(src):")])
mw = list(ids); MSB = os.path.expanduser("~/cfrisk_data/sysms"); SPM = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/systems_ms.json")))}
for p in sorted(glob.glob(f"{MSB}/ab/*.npz")):
    try: ALL[os.path.basename(p)[:-4]] = load(p)
    except Exception as e: print("skip", p, repr(e)[:80])
ms = sorted(i for i in ALL if i.startswith("ms")); print(len(mw), "meta-world", len(ms), "maniskill", flush=True)
def consts(src):
    A = np.zeros((2, 2)); b = np.zeros(2)
    for i in src:
        for f in FAMS:
            d = ALL[i]["fam"][f]; w = 1.0 / (d["tt"].mean() + 1e-9); A += w * np.array([[d["rr"].mean(), d["rc"].mean()], [d["rc"].mean(), d["cc"].mean()]]); b += w * np.array([d["rt"].mean(), d["ct"].mean()])
    return np.linalg.solve(A, b)
def one(sid, M, gc):
    num = {k: 0.0 for k in ("oi", "rr", "gconst", "prior", "oracle")}; sst = 0.0; ab = {}
    for f in FAMS:
        d = ALL[sid]["fam"][f]; al, be = pab(M, d["X"]); sse = lambda a_, b_: float((d["tt"] - 2 * a_ * d["rt"] - 2 * b_ * d["ct"] + a_ ** 2 * d["rr"] + b_ ** 2 * d["cc"] + 2 * a_ * b_ * d["rc"]).sum())
        th = np.linalg.solve(np.array([[d["rr"].sum(), d["rc"].sum()], [d["rc"].sum(), d["cc"].sum()]]) + 1e-12 * np.eye(2), np.array([d["rt"].sum(), d["ct"].sum()]))
        for k, v in (("oi", sse(0, 1)), ("rr", sse(1, 1)), ("gconst", sse(*gc)), ("prior", sse(al, be)), ("oracle", sse(*th))): num[k] += v
        sst += float(d["tt"].sum()); ab[f] = [float(th[0]), float(th[1]), float((al * d["rr"]).sum() / d["rr"].sum()), float((be * d["cc"]).sum() / d["cc"].sum())]
    return {**{f"r2_{k}": 1 - v / sst for k, v in num.items()}, "ab": ab}
def run(name, src, tgt, out):
    M = fit_mean(*gather(src)); gc = consts(src)
    for i in tgt:
        rec = dict(exp="sys_xeng", setting=name, sys=i, n_src=len(src), gconst=[float(gc[0]), float(gc[1])], **one(i, M, gc)); out.append(rec); open(os.path.join(ROOT, os.environ.get("XENG_OUT", "results/sys_xeng.jsonl")), "a").write(json.dumps(rec) + "\n")
def summ(name, R):
    R = [r for r in R if r["setting"] == name]; g = lambda k: np.array([r[k] for r in R])
    print(name, "n", len(R), "median R2", {k: round(float(np.median(g("r2_" + k))), 3) for k in ("oi", "rr", "gconst", "prior", "oracle")}, "prior>rr", int((g("r2_prior") > g("r2_rr")).sum()), "prior>gconst", int((g("r2_prior") > g("r2_gconst")).sum()),
          "alpha*", round(float(np.median([np.mean([r["ab"][f][0] for f in FAMS]) for r in R])), 2), "beta*", round(float(np.median([np.mean([r["ab"][f][1] for f in FAMS]) for r in R])), 2), flush=True)
R = []
run("mw->ms", mw, ms, R); summ("mw->ms", R)
run("ms->mw", ms, mw, R); summ("ms->mw", R)
for t in sorted({SPM[i]["task"] for i in ms}):
    tg = [i for i in ms if SPM[i]["task"] == t]; rest = [i for i in ms if SPM[i]["task"] != t]
    if len(rest) >= 5: run("ms_task", rest, tg, R)
    run("both->ms_task", mw + rest, tg, R)
summ("ms_task", R); summ("both->ms_task", R)
