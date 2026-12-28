"""A86b: gain head across engines. Stage 1 + gain head (scripts/sys_gain3.py fit2) trained on the 240 Meta-World systems,
evaluated on the ManiSkill systems in ~/cfrisk_data/sysms/ab. Same metrics as sys_gain3.py. -> results/sys_gain3_xeng.jsonl"""
import json, os, sys, glob
import numpy as np
src_ = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sys_gain3.py")).read(); exec(src_[:src_.index("splits = [")])
mw = list(ids)
for p in sorted(glob.glob(os.path.expanduser("~/cfrisk_data/sysms/ab/*.npz"))):
    try: ALL[os.path.basename(p)[:-4]] = load(p)
    except Exception as e: print("skip", p, repr(e)[:80])
tgt = sorted(i for i in ALL if i.startswith("ms")); print(len(mw), "->", len(tgt), flush=True); M = fit2(mw); R = {i: evals(i, M) for i in tgt}; q = dict(n=len(tgt)); line = f"mw->ms n={len(tgt)}"
for key, nm, hi in (("ope_", "OPE ratio", False), ("rm_", "RMSE/s", False), ("sp_", "spearman", True), ("au_", "harm AUROC", True)):
    A = {k: np.array([np.nanmean([R[i][f][key + k] for f in FAMS]) for i in tgt]) for k in MET}; med = {k: float(np.median(A[k] / (A["rr"] + 1e-12))) if key == "ope_" else float(np.nanmedian(A[k])) for k in MET}; win = {k: int(((A[k] > A["rr"]) if hi else (A[k] < A["rr"])).sum()) for k in MET}
    q[key + "med"] = med; q[key + "win"] = win; line += f"\n   {nm:11s} " + " ".join(f"{k} {med[k]:.3f}({win[k]})" for k in MET)
for key, orc, nm in (("", "oracle", "select"), ("_stay", "oracle_stay", "select+stay")):
    A = {k: np.array([R[i]["sel"][k + key] / (R[i]["sel"][orc] + 1e-12) for i in tgt]) for k in MET}; q["cap" + key + "_med"] = {k: float(np.median(A[k])) for k in MET}; q["cap" + key + "_win"] = {k: int((A[k] > A["rr"]).sum()) for k in MET}; line += f"\n   {nm:11s} " + " ".join(f"{k} {np.median(A[k]):.3f}({int((A[k] > A['rr']).sum())})" for k in MET)
q["per_sys"] = R; print(line, flush=True); open(os.path.join(ROOT, os.environ.get("XENG_OUT", "results/sys_gain3_xeng.jsonl")), "a").write(json.dumps(dict(exp="sys_gain3_xeng", split="mw->ms", res=q)) + "\n")
