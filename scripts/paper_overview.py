"""Method overview diagram (paper Figure 1), drawn with matplotlib so it can be previewed as PNG.
Three illustrated steps: (1) what residual reuse does and where its error comes from, (2) learning an error ranking on
training tasks that have twin outcomes, (3) ranking a batch of target queries that have factual logs only.
The glyphs are schematic: no data value in this figure is a measurement."""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, INK3, GRID = "#191919", "#666666", "#9a9a9a", "#e6e6e6"
BLUE, BLUEF, ORANGE, PANEL = "#257de0", "#dbe9fa", "#f47230", "#f6f6f6"
P = "′"
plt.rcParams.update({"font.family": "Nimbus Sans", "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
                     "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold", "font.size": 6.8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(5.5, 2.05)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 110); ax.set_ylim(0, 41); ax.axis("off")


def panel(x, w, num, title):
    ax.add_patch(FancyBboxPatch((x, 1), w, 38.5, boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec="none", zorder=0))
    ax.add_patch(Circle((x + 3.0, 36.0), 1.55, fc=INK, ec="none", zorder=2))
    ax.text(x + 3.0, 35.95, num, color="white", fontsize=6.4, weight="bold", ha="center", va="center", zorder=3)
    ax.text(x + 5.4, 36.0, title, fontsize=7.2, weight="bold", color=INK, va="center")


def arr(p0, p1, color=INK2, lw=0.9, ls="-", ms=6, rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def dot(x, y, fc, ec=None, r=0.85, lw=0.9, z=4):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec or fc, lw=lw, zorder=z))


# ---------------- panel 1: residual reuse --------------------------------------------------------------------
panel(1, 34, "1", "Residual reuse")
z0, yo, ma, mb = (6.0, 17.5), (17.0, 29.0), (21.0, 25.5), (24.0, 9.0)
TR = (mb[0] + yo[0] - ma[0], mb[1] + yo[1] - ma[1]); Y = (31.0, 17.2)
arr(z0, (yo[0] - 0.75, yo[1] - 0.75), color=INK, lw=1.0)                    # logged action
arr(z0, (Y[0] - 1.0, Y[1]), color=INK, lw=1.0, ls=(0, (2.5, 1.6)))     # alternative action
arr(ma, (yo[0] + 0.65, yo[1] - 0.75), color=INK3, lw=0.8)                   # residual of the logged action
arr(mb, (TR[0] + 0.65, TR[1] - 0.75), color=INK3, lw=0.8)                   # the same residual, reused
dot(*z0, INK, r=0.95); dot(*yo, INK); dot(*ma, "white", INK3); dot(*mb, "white", INK3)
ax.plot([TR[0], Y[0]], [TR[1], Y[1]], color=ORANGE, lw=1.1, ls=(0, (1.2, 1.2)), zorder=3)
dot(*TR, BLUE, r=0.95); dot(*Y, ORANGE, r=0.95)
ax.text(z0[0] - 1.6, z0[1], "$z$", fontsize=7, ha="right", va="center")
ax.text(yo[0] - 1.4, yo[1] + 0.6, "$y_{obs}$", fontsize=6.8, ha="right", va="center")
ax.text(ma[0] + 1.4, ma[1], r"$\hat\mu(z,a)$", fontsize=6.4, ha="left", va="center", color=INK2)
ax.text(mb[0] + 1.4, mb[1], rf"$\hat\mu(z,a{P})$", fontsize=6.4, ha="left", va="center", color=INK2)
ax.text(TR[0] - 1.4, TR[1] + 0.3, "$T_R$", fontsize=6.8, ha="right", va="center", color=BLUE)
ax.text(Y[0], Y[1] + 2.4, rf"$Y(a{P})$", fontsize=6.8, ha="center", va="center", color=ORANGE)
ax.text(27.6, 13.4, "error", fontsize=6.2, color=ORANGE, ha="left", va="top")
ax.text(10.0, 24.6, "$a$", fontsize=6.8, color=INK, ha="right"); ax.text(13.0, 16.4, f"$a{P}$", fontsize=6.8, color=INK, ha="center", va="top")
ax.text(18, 3.6, "the twin outcome exists only in simulation", fontsize=6.0, color=INK2, ha="center", style="italic")

# ---------------- panel 2: learn the ranking ------------------------------------------------------------------
panel(37, 34, "2", "Learn on training tasks")
for k, name in enumerate(["Lift", "Can", "Square"]):                   # stacked task cards, names stay visible
    x0, y0 = 39.5 + 1.6 * k, 24.0 - 3.6 * k
    ax.add_patch(FancyBboxPatch((x0, y0), 12.0, 7.4, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=INK3, lw=0.7, zorder=2 + k))
    ax.text(x0 + 1.0, y0 + 5.7, name, fontsize=6.0, ha="left", va="center", color=INK2, zorder=3 + k)
    if k == 2:
        ax.text(x0 + 6.0, y0 + 2.4, rf"$e=\|T_R-Y(a{P})\|^2$", fontsize=5.8, ha="center", va="center", color=ORANGE, zorder=6)
ax.text(46.8, 13.0, "twin outcomes\nlabel each error", fontsize=6.0, ha="center", va="top", color=INK2, linespacing=1.15)
arr((55.0, 17.0), (57.6, 17.0), color=INK2)
# mini scatter: ranked factual features vs error rank
gx0, gy0, gw, gh = 58.5, 9.0, 11.0, 22.0
ax.plot([gx0, gx0, gx0 + gw], [gy0 + gh, gy0, gy0], color=INK3, lw=0.7, zorder=2)
rs = np.random.RandomState(3); u = np.sort(rs.uniform(0.05, 0.95, 14)); v = np.clip(u + rs.normal(0, 0.12, 14), 0.04, 0.96)
ax.scatter(gx0 + gw * u, gy0 + gh * v, s=5, color=BLUE, zorder=3, lw=0)
ax.plot([gx0 + 0.5, gx0 + gw - 0.5], [gy0 + 1.0, gy0 + gh - 1.0], color=BLUE, lw=1.0, zorder=3)
ax.text(gx0 + gw / 2, gy0 - 1.6, r"features $\phi$, ranked", fontsize=5.9, ha="center", va="top", color=INK2)
ax.text(gx0 + 0.6, gy0 + gh + 0.4, "error rank", fontsize=5.9, ha="left", va="bottom", color=INK2)
ax.text(54.0, 3.6, "MetaCFR-S: rank average of C2 and C3v3", fontsize=6.0, ha="center", color=INK2, style="italic")

# ---------------- panel 3: rank the target batch --------------------------------------------------------------
panel(73, 36, "3", "Rank the target batch")
risk = np.array([0.18, 0.24, 0.31, 0.38, 0.47, 0.60, 0.78, 0.95])
for k, r in enumerate(risk):
    y = 29.0 - 2.75 * k; keep = k < 5
    ax.add_patch(FancyBboxPatch((88.0, y), 17.0 * r, 1.7, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=BLUE if keep else "white", ec=BLUE if keep else INK3, lw=0.0 if keep else 0.7, zorder=3,
                                hatch=None if keep else "//////"))
ax.plot([86.8, 86.8], [29.0 - 2.75 * 4, 30.7], color=BLUE, lw=0.8); ax.plot([86.8, 86.8], [29.0 - 2.75 * 7, 30.7 - 2.75 * 5], color=INK3, lw=0.8)
ax.text(85.8, 29.0 - 2.75 * 2 + 0.85, "keep $T_R$", fontsize=6.3, color=BLUE, ha="right", va="center")
ax.text(85.8, 29.0 - 2.75 * 6 + 0.85, "defer", fontsize=6.3, color=INK2, ha="right", va="center")
ax.text(96.5, 7.6, "predicted risk", fontsize=5.9, color=INK2, ha="center")
arr((88.0, 6.3), (105.5, 6.3), color=INK3, lw=0.7, ms=5)
ax.text(91, 3.0, "factual logs only; C2 adds proxy events", fontsize=6.0, color=INK2, ha="center", style="italic")

# ---------------- connectors between panels -------------------------------------------------------------------
for x in (35.0, 71.0):
    arr((x - 0.6, 20.0), (x + 2.6, 20.0), color=INK, lw=1.2, ms=8, z=5)

out = os.path.join(ROOT, "paper", "figures", "fig_overview.pdf"); fig.savefig(out)
prev = os.environ.get("CFRISK_FIG_PREVIEW")
if prev: fig.savefig(f"{prev}/fig_overview.png", dpi=220)
