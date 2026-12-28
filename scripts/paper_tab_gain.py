"""LaTeX tables of the gain-correction main line: paper/tab_gain.tex (held-out seeds 50-59, frozen scoring) and
paper/tab_gain_dev.tex (development check split: baselines added after the held-out scoring). The columns of our method
are shaded and headed 'Ours'; column groups name what each estimator is."""
import json, os
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = {"can": "Can", "lift": "Lift", "square": "Square", "tool_hang": "Tool Hang", "liftpeg": "LiftPeg", "pokecube": "PokeCube", "pullcube": "PullCube", "pickcube": "PickCube", "pushcube": "PushCube", "stackcube": "StackCube", "rollball": "RollBall"}
TASKS = list(NAME); F = [json.loads(l) for l in open(f"{ROOT}/results/final4_gain.jsonl")][-1]["per_task"]; SS = lambda a, b: r"\shortstack{%s\\%s}" % (a, b)
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj
K = ["gh", "goi", "avg", "lin", "base", "signed", "mlp", "method"]
head = "\n".join([r"\begin{tabular}{l rr rr rrr >{\columncolor{oursbg}}r r >{\columncolor{oursbg}}r}", r"\toprule",
    r" & \multicolumn{8}{c}{Error of the mean gain ($\downarrow$)} & \multicolumn{2}{c}{Per-query RMSE$/s$ ($\downarrow$)} \\", r"\cmidrule(lr){2-9}\cmidrule(lr){10-11}",
    r" & \multicolumn{2}{c}{Uncorrected} & \multicolumn{2}{c}{Simple combination} & \multicolumn{3}{c}{Learned on other tasks} & \multicolumn{1}{>{\columncolor{oursbg}}c}{\textbf{Ours}} & & \multicolumn{1}{>{\columncolor{oursbg}}c}{\textbf{Ours}} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
    "Task & " + " & ".join([SS("Residual", "reuse"), SS("Model", "prediction"), SS("Average", "of both"), SS("Linear", "map"), SS("Trees,", "base feat."), SS("Trees,", "2 estim."), SS("MLP,", "our inputs"), SS(r"\textbf{TwinCorr}", r"\textbf{(ours)}"), SS("Residual", "reuse"), SS(r"\textbf{TwinCorr}", r"\textbf{(ours)}")]) + r" \\", r"\midrule"]) + "\n"
rows = []; wins = {}
ph = holm(np.array([stats.ttest_rel(F[T]["ope_method"], F[T]["ope_gh"]).pvalue for T in TASKS])); ps = holm(np.array([stats.ttest_rel(F[T]["ope_method"], F[T]["ope_signed"]).pvalue for T in TASKS]))
for i, T in enumerate(TASKS):
    v = {k: np.mean(F[T]["ope_" + k]) for k in K}; best = min(v, key=v.get); sec = sorted(v, key=v.get)[1]; cell = lambda k: (r"\textbf{%.3f}" if k == best else r"\underline{%.3f}" if k == sec else "%.3f") % v[k]; wins[best] = wins.get(best, 0) + 1
    mark = ("$^{*}$" if ph[i] < 0.05 and v["method"] < v["gh"] else "") + ("$^{\\dagger}$" if ps[i] < 0.05 and v["method"] < v["signed"] else "") + ("$^{\\ddagger}$" if ps[i] < 0.05 and v["method"] > v["signed"] else "")
    rows.append(f"{NAME[T]} & " + " & ".join(cell(k) for k in K[:-1]) + f" & {cell('method')}{mark} & {np.mean(F[T]['rmse_gh']):.3f} & {np.mean(F[T]['rmse_method']):.3f} \\\\")
    if T == "tool_hang": rows.append(r"\addlinespace[2pt]")
M = lambda pre, k: np.mean([np.mean(F[T][pre + k]) for T in TASKS])
rows.append(r"\midrule" + "\n" + r"\textbf{Mean} & " + " & ".join(f"{M('ope_', k):.3f}" for k in K[:-1]) + f" & \\textbf{{{M('ope_', 'method'):.3f}}} & {M('rmse_', 'gh'):.3f} & \\textbf{{{M('rmse_', 'method'):.3f}}} \\\\")
below = lambda k: sum(np.mean(F[T]["ope_" + k]) < np.mean(F[T]["ope_gh"]) for T in TASKS)
rows.append(r"Improved & -- & " + " & ".join(str(below(k)) for k in K[1:-1]) + f" & {below('method')} & & \\\\")
rows.append(r"Relative & " + " & ".join(f"{M('ope_', k) / M('ope_', 'gh'):.2f}" for k in K[:-1]) + f" & \\textbf{{{M('ope_', 'method') / M('ope_', 'gh'):.2f}}} & & \\\\")
open(f"{ROOT}/paper/tab_gain.tex", "w").write(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
B = [json.loads(l) for l in open(f"{ROOT}/results/gain_baselines2.jsonl")]; B = [b for b in B if b["args"]["seeds"] == "5,6,7,8,9"][-1]["per_task"]; K2 = ["gh", "goi", "nn1", "nn5", "pc_shift", "pc_lin", "pc_xgb", "method"]
head = "\n".join([r"\begin{tabular}{l rr rr rrr >{\columncolor{oursbg}}r}", r"\toprule",
    r" & \multicolumn{2}{c}{Uncorrected} & \multicolumn{2}{c}{Matching (no model)} & \multicolumn{3}{c}{Calibration on the target's own logs} & \multicolumn{1}{>{\columncolor{oursbg}}c}{\textbf{Ours}} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
    "Task & " + " & ".join([SS("Residual", "reuse"), SS("Model", "prediction"), SS("1 nearest", "neighbour"), SS("5 nearest", "neighbours"), SS("Additive", "shift"), SS("Linear", "map"), SS("Boosted", "trees"), SS(r"\textbf{TwinCorr}", r"\textbf{(ours)}")]) + r" \\", r"\midrule"]) + "\n"
rows = []
for T in TASKS:
    v = {k: np.mean(B[T][k]) for k in K2}; best = min(v, key=v.get); rows.append(f"{NAME[T]} & " + " & ".join((r"\textbf{%.3f}" if k == best else "%.3f") % v[k] for k in K2) + r" \\")
    if T == "tool_hang": rows.append(r"\addlinespace[2pt]")
rows.append(r"\midrule" + "\n" + r"\textbf{Mean} & " + " & ".join((r"\textbf{%.3f}" if k == "method" else "%.3f") % np.mean([np.mean(B[T][k]) for T in TASKS]) for k in K2) + r" \\")
open(f"{ROOT}/paper/tab_gain_dev.tex", "w").write(head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"); print("ok")
