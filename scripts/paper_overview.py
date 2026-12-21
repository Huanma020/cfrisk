"""Method overview diagram (paper Figure 1), drawn with matplotlib so it can be previewed as PNG.
Two lanes: training tasks, where twin outcomes label the error, and the target task, where only factual logs exist.
The feature map is shared by both lanes; the learned map is fitted on the top lane and applied on the bottom lane."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, LINE, FILL, ACC, ACCF, LANE = "#191919", "#666666", "#b5b5b5", "#ffffff", "#257de0", "#e3eefb", "#f3f3f3"
P = "′"                                                    # prime inside mathtext renders without the STIX gap
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.2, "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.5, 2.35)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 110); ax.set_ylim(0, 47); ax.axis("off")


def box(x, y, w, h, text, fc=FILL, ec=LINE, lw=0.8, fs=7.0, color=INK, head=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=lw, zorder=2))
    if head:
        ax.text(x + w / 2, y + h - 2.3, head, ha="center", va="center", fontsize=fs, color=color, weight="bold", zorder=3)
        ax.text(x + w / 2, y + (h - 3.6) / 2, text, ha="center", va="center", fontsize=fs - 0.4, color=color, linespacing=1.3, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, linespacing=1.3, zorder=3)


def arrow(x0, y0, x1, y1, ls="-", color=INK2, lw=0.9, rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7,
                                connectionstyle=f"arc3,rad={rad}"))


# lanes: title and subtitle sit above the first column only, so the shared feature box can cross the lane gap
for y0, title, sub in [(24.5, "Training tasks", "twin outcomes available"), (1, "Target task", "factual logs only")]:
    ax.add_patch(FancyBboxPatch((0.8, y0), 108.4, 21.0, boxstyle="round,pad=0,rounding_size=1.5", fc=LANE, ec="none", zorder=0))
    ax.text(2.5, y0 + 19.0, title, fontsize=7.6, weight="bold", color=INK, va="center")
    ax.text(2.5, y0 + 16.2, sub, fontsize=6.6, color=INK2, va="center", style="italic")

# column 1: queries
box(2.5, 26.5, 22, 12, f"$(z, a, y_{{\\mathrm{{obs}}}})$, alternative $a{P}$\n$T_R = y_{{\\mathrm{{obs}}}} + \\hat\\mu(z,a{P}) - \\hat\\mu(z,a)$", head="logged queries")
box(2.5, 2.5, 22, 12, f"$q = (z, a, y_{{\\mathrm{{obs}}}}, a{P})$\nresidual reuse $T_R$, no $Y(a{P})$", head="batch of queries")
# column 2: shared features
box(29, 6, 18, 30, "ensemble contrast,\nlogged residual,\nper-coordinate\nsummaries\n\neach ranked\nwithin its batch", head="features $\\phi(q)$")
# column 3: labels
box(51, 31, 22, 12.5, f"restore the state, execute $a{P}$\nerror $e=\\|T_R - Y(a{P})\\|^2$", head="twin outcome")
box(51, 2.5, 22, 9.5, f"another demo's nearby state\nsupplies $a{P}$ and a noisy $e$", head="proxy events")
# column 4: detector
box(80, 26.5, 27, 13.5, "learn features $\\to$ error rank;\nrank average of C2 and C3v3", head="fit MetaCFR-S", fc=ACCF, ec=ACC, lw=1.0)
box(80, 2.5, 27, 13.5, "rank the batch by risk:\nkeep $T_R$ for the safest,\ndefer or discard the rest", head="apply to the target", fc=ACCF, ec=ACC, lw=1.0)

arrow(24.5, 32.5, 29, 32.5)                                   # queries -> features
arrow(24.5, 8.5, 29, 8.5)                                     # batch -> features
arrow(24.5, 37.5, 51, 39.0)                                   # queries -> twin outcome, passes above the feature box
arrow(73, 37.2, 80, 37.2)                                     # error label -> fit
ax.text(76.5, 38.2, "$e$", fontsize=6.8, color=INK2, ha="center")
arrow(47, 29.0, 80, 29.5)                                     # features -> fit
arrow(47, 16.5, 80, 13.0)                                     # features -> apply
arrow(66, 12, 83, 26.5, ls=(0, (3, 2)))                       # proxy events -> fit (C2 only)
ax.text(72.2, 20.0, "C2 only", fontsize=6.3, color=INK2, ha="right")
arrow(98, 26.5, 98, 16.0, color=ACC, lw=1.2)                  # transfer
ax.text(99.2, 21.25, "transfer", fontsize=6.4, color=ACC, va="center", ha="left")

out = os.path.join(ROOT, "paper", "figures", "fig_overview.pdf"); fig.savefig(out)
prev = os.environ.get("CFRISK_FIG_PREVIEW")
if prev: fig.savefig(f"{prev}/fig_overview.png", dpi=220)
