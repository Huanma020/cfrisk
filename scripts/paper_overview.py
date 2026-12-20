"""Method overview diagram (paper Figure 1), drawn with matplotlib so it can be previewed as PNG."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, LINE, FILL, ACC, ACCF = "#191919", "#666666", "#b5b5b5", "#f4f4f4", "#257de0", "#e3eefb"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.5, 2.25)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 110); ax.set_ylim(0, 45); ax.axis("off")

def box(x, y, w, h, text, fc=FILL, ec=LINE, lw=0.8, fs=7.2, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight="bold" if bold else "normal", linespacing=1.25)

def arrow(x0, y0, x1, y1, ls="-", color=INK2):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, ls=ls, shrinkA=1, shrinkB=1, mutation_scale=7))

# containers
for x0, title in [(1, "Training tasks (with twin outcomes)"), (75, "Target task (factual logs only)")]:
    ax.add_patch(FancyBboxPatch((x0, 2), 34, 38, boxstyle="round,pad=0.3,rounding_size=2", fc="white", ec=LINE, lw=0.8, ls=(0, (3, 2))))
    ax.text(x0 + 17, 42.3, title, ha="center", fontsize=7.4, color=INK, weight="bold")
# training side
box(3, 31, 30, 6.5, "logged $(z, a, y_{\\mathrm{obs}})$, alternative $a'$")
box(3, 19.5, 30, 8, "residual reuse\n$T_R = y_{\\mathrm{obs}} + \\hat\\mu(z,a') - \\hat\\mu(z,a)$")
box(3, 4.5, 30, 11.5, "twin outcome $Y(a')$:\nrestore full state, execute $a'$\nlabel: $\\|T_R - Y(a')\\|^2$ in top 20%?")
arrow(18, 31, 18, 27.7); arrow(18, 19.5, 18, 16.2)
# middle
box(40, 26, 30, 12, "factual features $\\phi(q)$\nensemble contrast, logged residual,\nper-coordinate summaries,\nranked within each file", fs=6.8)
box(40, 6, 30, 13.5, "MetaCFR-S: rank average of\nC2: twin labels + target proxies\nC3v3: + per-coordinate, context", fc=ACCF, ec=ACC, lw=1.0, fs=6.8)
arrow(33.6, 34, 39.4, 32.5); arrow(33.6, 10, 39.4, 11)
arrow(55, 26, 55, 19.9)
# target side
box(77, 31, 30, 6.5, "query $q = (z, a, y_{\\mathrm{obs}}, a')$")
box(77, 18, 30, 9, "proxy events from its own\ntrajectories (nearby state of\nanother demo supplies $a'$)", fs=6.8)
box(77, 4.5, 30, 9.5, "risk ranking of queries:\nkeep $T_R$, defer, or discard", fc=ACCF, ec=ACC, lw=1.0)
arrow(76.4, 34.2, 70.6, 33.5)
arrow(76.4, 21, 70.6, 16.5, ls=(0, (3, 2)))
ax.text(73.5, 20.6, "C2", fontsize=6.3, color=INK2, ha="center")
arrow(70.6, 10.5, 76.4, 9.5, color=ACC)
out = os.path.join(ROOT, "paper", "figures", "fig_overview.pdf"); fig.savefig(out)
prev = os.environ.get("CFRISK_FIG_PREVIEW")
if prev: fig.savefig(f"{prev}/fig_overview.png", dpi=220)
