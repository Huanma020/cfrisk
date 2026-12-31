"""A101: gain level on the ManiSkill image systems with everything (transport prior, predictive spread, gain head) trained on
the Meta-World image systems only (the gain section of scripts/img_score.py with the ManiSkill systems as targets).
env SYSIMG, MSIMG.  -> results/msimg_gain.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); DEV = os.environ.get("SYSIMG", "/var/tmp/cfrisk/sysimg340"); MS = os.environ.get("MSIMG", "/var/tmp/cfrisk/msimg"); FAMS = ("support", "local", "uniform", "flip")
g = open(os.path.join(HERE, "sys_gain.py")).read(); g = g[:g.index("def evals(sid, M):")]; n0 = g
g = g.replace('os.path.expanduser("~/cfrisk_data/sys1")', repr(DEV)).replace('"data/systems_stage1.json"', '"data/systems_img.json"').replace('f"{B}/ab/*.npz"', 'f"{B}/ab_physd/*.npz"'); assert g != n0
h = open(os.path.join(HERE, "sys_gain3.py")).read(); a_ = h.index("src_ = open("); b_ = h.index("\n", a_); h = h[:a_] + h[b_:]; h = h[:h.index("splits = [")]
G = {"__file__": os.path.join(HERE, "sys_gain3.py"), "__name__": "msimg_gain"}; exec(g, G); dev = list(G["ids"]); SPEC = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/systems_msimg.json")))}; T = sorted(SPEC)
for i in T: G["ALL"][i] = G["load"](f"{MS}/ab_physd/{i}.npz"); G["SP"][i] = SPEC[i]
for _v in G["ALL"].values():
    for _f in FAMS: _X = np.nan_to_num(np.asarray(_v["fam"][_f]["X"], dtype=np.float32), neginf=-30.0, posinf=30.0); _v["fam"][_f]["X"] = np.concatenate([_X, np.tile(np.nanmedian(_X[:, :6], 0).astype(np.float32), (len(_X), 1))], 1)
exec(h, G); MET = G["MET"]; M2 = G["fit2"](dev); PS = {}
for i in T:
    R = G["evals"](i, M2); o = {}
    for k in MET:
        for key in ("ope_", "rm_", "sp_", "au_"): o[key + k] = float(np.nanmean([R[f][key + k] for f in FAMS]))
        o["cap_" + k] = R["sel"][k] / (R["sel"]["oracle"] + 1e-12); o["caps_" + k] = R["sel"][k + "_stay"] / (R["sel"]["oracle_stay"] + 1e-12)
    PS[i] = o
md = lambda f: float(np.median([f(PS[i]) for i in T])); sh = lambda f: float(np.mean([bool(f(PS[i])) for i in T]))
out = dict(n=len(T), median={k: md(lambda q: q[k]) for k in PS[T[0]]}, ratio_gh=md(lambda q: q["ope_gh"] / (q["ope_rr"] + 1e-12)), ratio_abr=md(lambda q: q["ope_abr"] / (q["ope_rr"] + 1e-12)), sel_gh_above_rr=sh(lambda q: q["cap_gh"] > q["cap_rr"]), sel_abr_above_rr=sh(lambda q: q["cap_abr"] > q["cap_rr"]), rmse_gh_below_rr=sh(lambda q: q["rm_gh"] < q["rm_rr"]), mean_gh_below_rr=sh(lambda q: q["ope_gh"] < q["ope_rr"]), per_sys=PS)
json.dump(out, open(os.path.join(ROOT, "results/msimg_gain.json"), "w")); m = out["median"]
print("selection share of oracle: reuse %.3f model %.3f sampled %.3f gain head %.3f | gain head above reuse %.0f%% sampled above %.0f%%" % (m["cap_rr"], m["cap_oi"], m["cap_abr"], m["cap_gh"], 100 * out["sel_gh_above_rr"], 100 * out["sel_abr_above_rr"]))
print("RMSE/sd: reuse %.3f model %.3f sampled %.3f gain head %.3f (below reuse %.0f%%) | rank corr %.3f %.3f %.3f %.3f | mean-gain ratio gh %.2f (better %.0f%%) sampled %.2f" % (m["rm_rr"], m["rm_oi"], m["rm_abr"], m["rm_gh"], 100 * out["rmse_gh_below_rr"], m["sp_rr"], m["sp_oi"], m["sp_abr"], m["sp_gh"], out["ratio_gh"], 100 * out["mean_gh_below_rr"], out["ratio_abr"]))
