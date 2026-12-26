"""Appendix tables for the third held-out set and the proxy diagnostic, generated from logged results only."""
import json, os
R = {}
for f in ("results/final3_compare.jsonl", "results/final3b_compare.jsonl"):
    for l in open(f): d = json.loads(l); R[d["name"]] = d["per_task"]
T = ["can", "lift", "square", "liftpeg", "pokecube", "pullcube"]; H = ["Can", "Lift", "Square", "LiftPeg", "PokeCube", "PullCube"]
def row(name, key, lab, star=True):
    pt = R[name]; v = [pt[t][f"margin_{key}"] for t in T]; p = [pt[t][f"p_holm_{key}"] for t in T]
    c = [f"${x:+.3f}$" + (("$^{*}$" if q < 0.05 else "") if star else "") for x, q in zip(v, p)]
    return f"{lab} & " + " & ".join(c) + f" & ${sum(v)/6:+.3f}$ \\\\"
L = [r"\begin{tabular}{lccccccc}", r"\toprule", "Detector & " + " & ".join(H) + r" & Mean \\", r"\midrule",
     r"\multicolumn{8}{l}{\emph{Margin over the oracle-selected single score}}\\",
     row("A_B_MetaCFR-S", "best", "MetaCFR-S")]
for n, lab in (("H_xgb_reg", "XGBoost, regression"), ("H_xgb_cls", "XGBoost, classification"), ("H_xgb_rank", "XGBoost, pairwise ranking"), ("H_cat_reg", "CatBoost"),
               ("H_lgbm_reg", "LightGBM"), ("H_rf", "Random forest"), ("H_MetaCFR-S-trees", "XGBoost on both members' inputs"), ("C_TO", r"MetaCFR-S for $\TO$"),
               ("D_wm_small", "world model: width 128"), ("D_wm_e3", "world model: three members"), ("D_wm_frac25", r"world model: 25\% data"), ("D_wm_steps5k", "world model: 5k steps"),
               ("F_xsim", "other simulator only"), ("G_ZL", "no twin labels"), ("F_xsim+ZL", "other simulator + no-twin members")):
    L.append(row(n, "best", lab))
L += [r"\midrule", r"\multicolumn{8}{l}{\emph{MetaCFR-S minus the row's detector}}\\"]
for k, lab in (("vs:Bbase", "MLP on ranks"), ("vs:Blin_bce", "Logistic regression on ranks"), ("vs:Blin_mse", "Linear regression on ranks"), ("vs:Braw_lin", "Linear regression on log features"), ("vs:Braw_mlp", "MLP on log features")):
    L.append(row("A_B_MetaCFR-S", k, lab))
for k, lab in (("vs:Gxgb_reg", "XGBoost, regression"), ("vs:Gxgb_cls", "XGBoost, classification"), ("vs:Gxgb_rank", "XGBoost, pairwise ranking"), ("vs:Gcat_reg", "CatBoost"), ("vs:Glgbm_reg", "LightGBM"),
               ("vs:Grf", "Random forest"), ("vs:Gxgb_reg_C", "XGBoost on MetaCFR-C inputs")):
    L.append(row("H_MetaCFR-S_vs_trees", k, lab))
L += [r"\bottomrule", r"\end{tabular}"]
open("paper/tab_h3.tex", "w").write("\n".join(L) + "\n")
T2 = ["tool_hang", "pickcube", "pushcube", "stackcube", "rollball"]
def row2(name, key, lab):
    pt = R[name]; v = [pt[t][f"margin_{key}"] for t in T2]; p_ = [pt[t][f"p_holm_{key}"] for t in T2]
    return f"{lab} & " + " & ".join(f"${x:+.3f}$" + ("$^{*}$" if q < 0.05 else "") for x, q in zip(v, p_)) + f" & ${sum(v)/5:+.3f}$ \\\\"
L = [r"\begin{tabular}{lcccccc}", r"\toprule", r"Detector & Tool Hang & PickCube & PushCube & StackCube & RollBall & Mean \\", r"\midrule",
     row2("E_newtasks", "best", "MetaCFR-S, margin over best single score"), row2("E_newtasks", "vs:Bbasen", "MetaCFR-S minus MLP on ranks"),
     row2("Gn_ZL_newtasks", "best", "no twin labels, margin over best single score"), r"\bottomrule", r"\end{tabular}"]
open("paper/tab_h3new.tex", "w").write("\n".join(L) + "\n")
P = [json.loads(l) for l in open("results/proxy_mechanism.jsonl")][-1]["res"]
L = [r"\begin{tabular}{lcccccc}", r"\toprule", " & " + " & ".join(H) + r" \\", r"\midrule"]
for k, lab in (("temp", "temporal partners"), ("temp_strat", "temporal, within state-distance strata"), ("nbr", "neighbour partners"), ("nbr_strat", "neighbour, within strata")):
    L.append(lab + " & " + " & ".join(f"${P[t][k]['spearman_with_twin']:.2f}$" for t in T) + r" \\")
L += [r"\midrule", r"corr.\ of temporal proxy label with state distance & " + " & ".join(f"${P[t]['rho_label_statedist']['temp']:.2f}$" for t in T) + r" \\", r"\bottomrule", r"\end{tabular}"]
open("paper/tab_proxy.tex", "w").write("\n".join(L) + "\n")
print(open("paper/tab_h3.tex").read()[:1500])
