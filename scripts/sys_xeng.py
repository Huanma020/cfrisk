"""Stage 1b: leave-one-ENGINE-out with the system population. Engines: mw (240 Meta-World systems, MuJoCo/Sawyer),
ms (ManiSkill3 tasks, PhysX/Panda), rm (RoboMimic tasks, MuJoCo robosuite/Panda, human demonstrations).
Settings: target engine E, sources = all systems of the other engines; also sources = Meta-World population only.
Same model and metrics as scripts/sys_eval.py (env CTX, CLIP, CTXSEL)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(ROOT, "scripts/sys_eval.py")).read().split("splits = [")[0])
RM = ("can", "lift", "square", "tool_hang")
for p in sorted(glob.glob(f"{B}/ab_x/*.npz")): ALL["x_" + os.path.basename(p)[:-4]] = [dict(d, sid="x_" + d["sid"]) for d in load(p)]
eng = lambda i: "mw" if not i.startswith("x_") else ("rm" if i[2:].rsplit("_s", 1)[0] in RM else "ms"); ids = sorted(ALL); print({e: sum(eng(i) == e for i in ids) for e in ["mw", "ms", "rm"]}, flush=True); res = {}
for name, tgt_e, src_e in [("mw->ms", "ms", ["mw"]), ("mw->rm", "rm", ["mw"]), ("mw+rm->ms", "ms", ["mw", "rm"]), ("mw+ms->rm", "rm", ["mw", "ms"]), ("ms+rm->mw", "mw", ["ms", "rm"])]:
    tgt = [i for i in ids if eng(i) == tgt_e]; src = [i for i in ids if eng(i) in src_e]; M = {mode: fit(src, mode) for mode in ["ab", "b0"]}; R = {i: {mode: r2s(i, M[mode]) for mode in M} for i in tgt}
    ps = {i: dict(ab=float(np.mean([R[i]["ab"][f]["m"] for f in FAMS])), b0=float(np.mean([R[i]["b0"][f]["m"] for f in FAMS])), rr=float(np.mean([R[i]["ab"][f]["rr"] for f in FAMS])), oi=float(np.mean([R[i]["ab"][f]["oi"] for f in FAMS]))) for i in tgt}
    fam = {f: {k: float(np.mean([R[i]["ab"][f][k] for i in tgt])) for k in ["m", "rr", "oi", "alpha", "beta"]} for f in FAMS}; res[name] = dict(per_sys=ps, fam=fam)
    md = lambda k: np.median([v[k] for v in ps.values()]); mn = lambda k: np.mean([v[k] for v in ps.values()])
    print(f"{name:10s} n={len(tgt):3d} src={len(src):3d} | mean rr {mn('rr'):.3f} oi {mn('oi'):.3f} b0 {mn('b0'):.3f} ab {mn('ab'):.3f} | median rr {md('rr'):.3f} ab {md('ab'):.3f} | ab>rr {sum(v['ab'] > v['rr'] for v in ps.values())}/{len(tgt)} ab>oi {sum(v['ab'] > v['oi'] for v in ps.values())} ab>b0 {sum(v['ab'] > v['b0'] for v in ps.values())} | " + " ".join(f"{f[:3]} {fam[f]['rr']:.2f}>{fam[f]['m']:.2f}(a{fam[f]['alpha']:.2f},b{fam[f]['beta']:.2f})" for f in FAMS), flush=True)
    if tgt_e != "mw":
        tasks_ = sorted({i[2:].rsplit("_s", 1)[0] for i in tgt}); print("    " + "  ".join(f"{t} {np.mean([ps[i]['rr'] for i in tgt if i[2:].rsplit('_s', 1)[0] == t]):.2f}>{np.mean([ps[i]['ab'] for i in tgt if i[2:].rsplit('_s', 1)[0] == t]):.2f}" for t in tasks_), flush=True)
open(os.path.join(ROOT, "results/sys_xeng.jsonl"), "a").write(json.dumps(dict(exp="sys_xeng", ctx=CTX, clip=CLIP, ctxsel=CTXSEL, res=res)) + "\n")
