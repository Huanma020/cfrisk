"""Figure 1 of the gain-correction paper (schematic, no data): (a) the two estimates of a counterfactual gain, (b) cross-task correction.
Plain pipeline drawing: no cards or badges; same type and colours as the result figures (figstyle)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import figstyle as fs
from figstyle import C, plt
from matplotlib.patches import Rectangle, FancyArrowPatch

W, H = 5.5, 2.0
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(fontsize=7, ha="center", va="center", color=C["ink"]), **k})


def arrow(p, q, color=C["ink"], lw=0.9, ls="-", ms=7, **k):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=3, **k))


def dot(p, fc, ec=None, s=22):
    ax.scatter(*p, s=s, c=fc, edgecolors=ec or fc, linewidths=0.9, zorder=5)


# ---------- (a) residual reuse ----------
T(0.05, 1.89, "(a) Two estimates of a counterfactual gain", fontsize=8.5, fontweight="bold", ha="left")
z, yo, Ya = np.array([0.22, 0.80]), np.array([0.92, 1.52]), np.array([1.52, 0.50])
mu_a, mu_b = np.array([0.80, 1.17]), np.array([1.02, 0.42]); r = yo - mu_a; TR = mu_b + r
arrow(z, yo - 0.045 * (yo - z) / np.linalg.norm(yo - z)); arrow(z, Ya - 0.05 * (Ya - z) / np.linalg.norm(Ya - z), ls=(0, (3, 2)))
for m in (mu_a, mu_b): ax.plot([z[0], m[0]], [z[1], m[1]], color=C["neutral"], lw=0.7, zorder=2)
arrow(mu_a, mu_a + 0.86 * r, color=C["gold"], lw=1.1, ms=6); arrow(mu_b, mu_b + 0.86 * r, color=C["gold"], lw=1.1, ms=6)

dot(z, C["ink"]); dot(yo, C["ink"]); dot(Ya, "white", C["ink"]); dot(mu_a, "white", C["neutral"], 16); dot(mu_b, C["ens"], C["ens"], 18); dot(TR, C["meta"])
T(z[0] - 0.09, z[1], "$z$", fontsize=8); T(0.46, 1.24, "$a$", fontsize=8); T(0.66, 0.81, r"$a^{\!\prime}$", fontsize=8)
T(yo[0] + 0.05, yo[1] + 0.10, r"$y_{\mathrm{obs}}$", fontsize=8)
T(Ya[0] + 0.02, Ya[1] - 0.13, r"$Y(a^{\!\prime})$", fontsize=8)
T(mu_a[0] + 0.07, mu_a[1] - 0.12, r"$\hat\mu(z,a)$", fontsize=7, color=C["ink2"], ha="left")
T(mu_b[0] - 0.10, mu_b[1] - 0.12, r"$T_O$", fontsize=8, color=C["ens"], fontweight="bold")
T(mu_a[0] + 0.14, mu_a[1] + 0.16, "$r$", fontsize=8, color="#B37700"); T(mu_b[0] + 0.12, mu_b[1] + 0.05, "$r$", fontsize=8, color="#B37700")
T(TR[0] + 0.04, TR[1] + 0.12, r"$T_R$", fontsize=8, color=C["meta"], fontweight="bold")

G = np.array([1.60, 1.30]); ax.scatter(*G, marker="*", s=70, c=C["gold"], edgecolors="#B37700", linewidths=0.6, zorder=6); T(G[0] + 0.02, G[1] + 0.13, "goal", fontsize=7, color="#B37700")
for p, col in ((Ya, C["ink"]), (TR, C["meta"]), (mu_b, C["ens"])): ax.plot([p[0], G[0]], [p[1], G[1]], color=col, lw=0.6, ls=(0, (1, 1.6)), zorder=1)
T(0.05, 0.19, r"$g=c(y_{\mathrm{obs}})-c(Y(a^{\!\prime}))$,  $c$ = distance to goal", fontsize=6.8, ha="left", color=C["ink2"])
T(0.05, 0.06, r"$\hat g$ uses $T_R=\hat\mu(z,a^{\!\prime})+r$;  $\hat g_O$ uses $T_O=\hat\mu(z,a^{\!\prime})$", fontsize=6.8, ha="left", color=C["ink2"])
ax.plot([1.80, 1.80], [0.06, 1.78], color=C["grid"], lw=0.8)

# ---------- (b) cross-task correction ----------
T(1.92, 1.89, "(b) Train on twin gains of other tasks, apply to the target", fontsize=8.5, fontweight="bold", ha="left")
rng = np.random.default_rng(3); cs = 0.062; nr, nc = 6, 5


def matrix(x0, y0, labelled):
    g = rng.uniform(0.25, 0.9, (nr, nc))
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((x0 + j * cs, y0 + i * cs), cs, cs, fc=str(g[i, j]), ec="white", lw=0.4, zorder=3))
    xe = x0 + nc * cs + 0.05; e = rng.uniform(-1, 1, nr)
    for i in range(nr):
        if labelled: ax.add_patch(Rectangle((xe, y0 + i * cs), cs, cs, fc=plt.cm.RdBu(0.5 + 0.38 * e[i]), ec="white", lw=0.4, zorder=3))
        else: ax.add_patch(Rectangle((xe, y0 + i * cs), cs, cs, fc="white", ec=C["neutral"], lw=0.5, ls=(0, (1.5, 1.2)), zorder=3))
    return xe + cs


x0 = 2.02; yt, yb = 1.12, 0.36
for k in (2, 1):
    ax.add_patch(Rectangle((x0 + 0.045 * k, yt + 0.045 * k), nc * cs + 0.05 + cs, nr * cs, fc="white", ec=C["neutral"], lw=0.6, zorder=2 - 0.1 * k))
xr = matrix(x0, yt, True); matrix(x0, yb, False)
T(x0 + nc * cs / 2, yt - 0.07, r"$x$", fontsize=7.5); T(xr - cs / 2, yt - 0.07, r"$g$", fontsize=7.5)
T(x0 + nc * cs / 2, yb - 0.07, r"$x$", fontsize=7.5); T(xr - cs / 2, yb - 0.075, "?", fontsize=7, color=C["ink2"])
T(1.92, 1.70, "Source tasks", fontsize=7.2, fontweight="bold", ha="left"); T(2.56, 1.70, "replay gives twin gains", fontsize=6.6, ha="left", color=C["ink2"])
T(1.92, 0.86, "Target task", fontsize=7.2, fontweight="bold", ha="left"); T(2.50, 0.86, "factual logs only", fontsize=6.6, ha="left", color=C["ink2"])

bx0, bx1, by0, by1 = 3.20, 4.14, 0.30, 1.56
ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="white", ec=C["ink"], lw=0.9, zorder=2))
T((bx0 + bx1) / 2, 1.45, "Corrector", fontsize=7.5, fontweight="bold")
T((bx0 + bx1) / 2, 1.31, r"$x\ \mapsto\ g/s$", fontsize=7.5)
ax.add_patch(Rectangle((bx0 + 0.07, 0.40), bx1 - bx0 - 0.14, 0.78, fc="#EAF3FA", ec=C["meta"], lw=0.8, zorder=3))
T((bx0 + bx1) / 2, 1.09, "factual inputs $x$", fontsize=6.6, color=C["meta"], fontweight="bold", zorder=4)
for y, t in ((0.95, r"$\hat g/s,\ \ \hat g_O/s$"), (0.80, r"$t$-statistic of $\hat g$"), (0.65, "over the ensemble"), (0.50, "9 scale-free ratios")):
    T((bx0 + bx1) / 2, y, t, fontsize=6.3, color=C["ink"], zorder=4)
arrow((xr + 0.12, yt + 0.19), (bx0, yt + 0.19)); T((xr + 0.12 + bx0) / 2, yt + 0.27, "train", fontsize=6.6, style="italic")
T((xr + 0.12 + bx0) / 2, yt + 0.10, "robust loss", fontsize=5.9, color=C["ink2"])
arrow((xr + 0.03, yb + 0.19), (bx0, yb + 0.19)); T((xr + 0.03 + bx0) / 2, yb + 0.27, "apply", fontsize=6.6, style="italic")

# output: calibration sketch
ox, oy, ow, oh = 4.64, 0.50, 0.78, 0.92
arrow((bx1, 0.93), (ox - 0.17, 0.93))
ax.plot([ox, ox + ow], [oy, oy], color=C["ink"], lw=0.7); ax.plot([ox, ox], [oy, oy + oh], color=C["ink"], lw=0.7)
ax.plot([ox, ox + ow], [oy, oy + oh], color=C["ink2"], lw=0.6, ls=(0, (3, 2)))
u = np.linspace(0.04, 0.96, 9)
ax.plot(ox + u * ow, oy + (0.5 + 0.52 * (u - 0.5)) * oh, "-s", color=C["neutral"], ms=2.2, lw=0.9, zorder=4)
ax.plot(ox + u * ow, oy + (u + 0.03 * np.sin(7 * u)) * oh, "-o", color=C["meta"], ms=2.4, lw=1.1, zorder=5)
T(ox + ow / 2, oy - 0.10, "estimated gain", fontsize=6.6, color=C["ink2"]); T(ox - 0.08, oy + oh / 2, "true gain", fontsize=6.6, color=C["ink2"], rotation=90)
T(ox + 0.60, oy + 0.20, "uncorrected", fontsize=6.3, color=C["ink2"]); T(ox + 0.30, oy + 0.78, "corrected", fontsize=6.3, color=C["meta"], fontweight="bold")
T(ox - 0.20, 1.70, "Corrected target gains", fontsize=7.2, fontweight="bold", ha="left")
fs.save(fig, "fig_overview2")
