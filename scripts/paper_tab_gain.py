"""LaTeX tables of the gain-correction main line: paper/tab_gain.tex (held-out seeds 50-59, frozen scoring) and
paper/tab_gain_dev.tex (development check split: baselines added after the held-out scoring)."""
import json, os
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = {"can": "Can", "lift": "Lift", "square": "Square", "tool_hang": "Tool Hang", "liftpeg": "LiftPeg", "pokecube": "PokeCube", "pullcube": "PullCube", "pickcube": "PickCube", "pushcube": "PushCube", "stackcube": "StackCube", "rollball": "RollBall"}
TASKS = list(NAME); F = [json.loads(l) for l in open(f"{ROOT}/results/final4_gain.jsonl")][-1]["per_task"]
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(run, 1)
    return adj
K = ["gh", "goi", "avg", "lin", "base", "signed", "mlp", "method"]; rows = []
ph = holm(np.array([stats.ttest_rel(F[T]["ope_method"], F[T]["ope_gh"]).pvalue for T in TASKS])); ps = holm(np.array([stats.ttest_rel(F[T]["ope_method"], F[T]["ope_signed"]).pvalue for T in TASKS]))
for i, T in enumerate(TASKS):
    v = {k: np.mean(F[T]["ope_" + k]) for k in K}; best = min(v, key=v.get); cell = lambda k: (r"\textbf{%.3f}" if k == best else "%.3f") % v[k]
    mark = ("$^{*}$" if ph[i] < 0.05 and v["method"] < v["gh"] else "") + ("$^{\\dagger}$" if ps[i] < 0.05 and v["method"] < v["signed"] else "") + ("$^{\\ddagger}$" if ps[i] < 0.05 and v["method"] > v["signed"] else "")
    rows.append(f"{NAME[T]} & " + " & ".join(cell(k) for k in K[:-1]) + f" & {cell('method')}{mark} & {np.mean(F[T]['rmse_gh']):.3f} & {np.mean(F[T]['rmse_method']):.3f} \\\\")
    if T == "tool_hang": rows.append(r"\addlinespace[2pt]")
M = lambda pre, k: np.mean([np.mean(F[T][pre + k]) for T in TASKS])
rows.append(r"\midrule" + "\nMean & " + " & ".join(f"{M('ope_', k):.3f}" for k in K[:-1]) + f" & \\textbf{{{M('ope_', 'method'):.3f}}} & {M('rmse_', 'gh'):.3f} & {M('rmse_', 'method'):.3f} \\\\")
open(f"{ROOT}/paper/tab_gain.tex", "w").write("\\begin{tabular}{lrrrrrrrrrr}\n\\toprule\n & RR & $T_{\\mathrm{O}}$ & Avg & Lin & Base & Signed & MLP & Ours & \\multicolumn{2}{c}{RMSE$/s$: RR, ours} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
B = [json.loads(l) for l in open(f"{ROOT}/results/gain_baselines2.jsonl")]; B = [b for b in B if b["args"]["seeds"] == "5,6,7,8,9"][-1]["per_task"]; K2 = ["gh", "goi", "nn1", "nn5", "pc_shift", "pc_lin", "pc_xgb", "method"]; rows = []
for T in TASKS:
    v = {k: np.mean(B[T][k]) for k in K2}; best = min(v, key=v.get); rows.append(f"{NAME[T]} & " + " & ".join((r"\textbf{%.3f}" if k == best else "%.3f") % v[k] for k in K2) + r" \\")
rows.append(r"\midrule" + "\nMean & " + " & ".join(f"{np.mean([np.mean(B[T][k]) for T in TASKS]):.3f}" for k in K2) + r" \\")
open(f"{ROOT}/paper/tab_gain_dev.tex", "w").write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & RR & $T_{\\mathrm{O}}$ & NN-1 & NN-5 & PC shift & PC linear & PC trees & Ours \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"); print(open(f"{ROOT}/paper/tab_gain.tex").read())
