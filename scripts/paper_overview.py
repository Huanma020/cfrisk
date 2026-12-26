"""Figure 1 (schematic, no data): (a) residual reuse and its error, (b) MetaCFR-S data flow.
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
T(0.05, 1.89, "(a) Residual reuse and its error", fontsize=8.5, fontweight="bold", ha="left")
z, yo, Ya = np.array([0.22, 0.80]), np.array([0.92, 1.52]), np.array([1.52, 0.50])
mu_a, mu_b = np.array([0.80, 1.17]), np.array([1.02, 0.42]); r = yo - mu_a; TR = mu_b + r
arrow(z, yo - 0.045 * (yo - z) / np.linalg.norm(yo - z)); arrow(z, Ya - 0.05 * (Ya - z) / np.linalg.norm(Ya - z), ls=(0, (3, 2)))
for m in (mu_a, mu_b): ax.plot([z[0], m[0]], [z[1], m[1]], color=C["neutral"], lw=0.7, zorder=2)
arrow(mu_a, mu_a + 0.86 * r, color=C["gold"], lw=1.1, ms=6); arrow(mu_b, mu_b + 0.86 * r, color=C["gold"], lw=1.1, ms=6)
ax.plot([TR[0], Ya[0]], [TR[1], Ya[1]], color=C["ens"], lw=1.2, ls=(0, (1, 1.2)), zorder=4)
dot(z, C["ink"]); dot(yo, C["ink"]); dot(Ya, "white", C["ink"]); dot(mu_a, "white", C["neutral"], 16); dot(mu_b, "white", C["neutral"], 16); dot(TR, C["meta"])
T(z[0] - 0.09, z[1], "$z$", fontsize=8); T(0.46, 1.24, "$a$", fontsize=8); T(0.66, 0.81, r"$a^{\!\prime}$", fontsize=8)
T(yo[0] + 0.05, yo[1] + 0.10, r"$y_{\mathrm{obs}}$", fontsize=8)
T(Ya[0] + 0.02, Ya[1] - 0.13, r"$Y(a^{\!\prime})$", fontsize=8)
T(mu_a[0] + 0.07, mu_a[1] - 0.12, r"$\hat\mu(z,a)$", fontsize=7, color=C["ink2"], ha="left")
T(mu_b[0] - 0.02, mu_b[1] - 0.13, r"$\hat\mu(z,a^{\!\prime})$", fontsize=7, color=C["ink2"])
T(mu_a[0] + 0.14, mu_a[1] + 0.16, "$r$", fontsize=8, color="#B37700"); T(mu_b[0] + 0.12, mu_b[1] + 0.05, "$r$", fontsize=8, color="#B37700")
T(TR[0] + 0.04, TR[1] + 0.12, r"$T_R$", fontsize=8, color=C["meta"], fontweight="bold")
T(1.42, 0.74, r"$e_{\mathrm{rr}}$", fontsize=8, color=C["ens"])
T(0.05, 0.10, r"$T_R=\hat\mu(z,a^{\!\prime})+r$,  $r=y_{\mathrm{obs}}-\hat\mu(z,a)$", fontsize=6.8, ha="left", color=C["ink2"])
ax.plot([1.80, 1.80], [0.06, 1.78], color=C["grid"], lw=0.8)

# ---------- (b) MetaCFR-S ----------
T(1.92, 1.89, "(b) MetaCFR-S: train on twin-labelled tasks, rank a target batch", fontsize=8.5, fontweight="bold", ha="left")
rng = np.random.default_rng(3); cs = 0.062; nr, nc = 6, 5


def matrix(x0, y0, labelled):
    g = rng.uniform(0.25, 0.9, (nr, nc))
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((x0 + j * cs, y0 + i * cs), cs, cs, fc=str(g[i, j]), ec="white", lw=0.4, zorder=3))
    xe = x0 + nc * cs + 0.05; e = np.sort(rng.uniform(0, 1, nr)) if labelled else None
    for i in range(nr):
        if labelled: ax.add_patch(Rectangle((xe, y0 + i * cs), cs, cs, fc=plt.cm.Oranges(0.15 + 0.7 * rng.permutation(e)[0] if False else 0.15 + 0.7 * e[(i * 5) % nr]), ec="white", lw=0.4, zorder=3))
        else: ax.add_patch(Rectangle((xe, y0 + i * cs), cs, cs, fc="white", ec=C["neutral"], lw=0.5, ls=(0, (1.5, 1.2)), zorder=3))
    return xe + cs


x0 = 2.02; yt, yb = 1.12, 0.36
for k in (2, 1):                                           # further source tasks behind the front one
    ax.add_patch(Rectangle((x0 + 0.045 * k, yt + 0.045 * k), nc * cs + 0.05 + cs, nr * cs, fc="white", ec=C["neutral"], lw=0.6, zorder=2 - 0.1 * k))
xr = matrix(x0, yt, True); matrix(x0, yb, False)
T(x0 + nc * cs / 2, yt - 0.07, r"$\phi$", fontsize=7.5); T(xr - cs / 2, yt - 0.07, r"$e_{\mathrm{rr}}$", fontsize=7, color=C["ens"])
T(x0 + nc * cs / 2, yb - 0.07, r"$\phi$", fontsize=7.5); T(xr - cs / 2, yb - 0.075, "?", fontsize=7, color=C["ink2"])
T(1.92, 1.70, "Source tasks", fontsize=7.2, fontweight="bold", ha="left"); T(2.56, 1.70, "simulator, twin errors", fontsize=6.6, ha="left", color=C["ink2"])
T(1.92, 0.86, "Target task", fontsize=7.2, fontweight="bold", ha="left"); T(2.50, 0.86, "factual logs only", fontsize=6.6, ha="left", color=C["ink2"])

bx0, bx1, by0, by1 = 3.18, 4.08, 0.30, 1.56
ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="white", ec=C["ink"], lw=0.9, zorder=2))
T((bx0 + bx1) / 2, 1.45, "MetaCFR-S", fontsize=7.5, fontweight="bold")
for y, n, d in ((1.06, "MetaCFR-P", "top-20% classifier"), (0.70, "MetaCFR-C", "error-rank regressor")):
    ax.add_patch(Rectangle((bx0 + 0.07, y), bx1 - bx0 - 0.14, 0.29, fc="#EAF3FA", ec=C["meta"], lw=0.8, zorder=3))
    T((bx0 + bx1) / 2, y + 0.20, n, fontsize=6.8, color=C["meta"], fontweight="bold", zorder=4); T((bx0 + bx1) / 2, y + 0.08, d, fontsize=5.9, color=C["ink2"], zorder=4)
T((bx0 + bx1) / 2, 0.50, "average of ranks", fontsize=6.6, style="italic")
ax.plot([(bx0 + bx1) / 2] * 2, [0.58, 0.70], color=C["ink"], lw=0.7, zorder=3)

arrow((xr + 0.12, yt + 0.19), (bx0, yt + 0.19)); T((xr + 0.12 + bx0) / 2, yt + 0.27, "train", fontsize=6.6, style="italic")
T((xr + 0.12 + bx0) / 2, yt + 0.10, "batch ranks", fontsize=5.9, color=C["ink2"])
arrow((xr + 0.03, yb + 0.12), (bx0, yb + 0.12)); T((xr + 0.03 + bx0) / 2, yb + 0.04, "score", fontsize=6.6, style="italic")
arrow((xr + 0.03, yb + 0.25), (bx0, 0.80), color=C["ink2"], lw=0.8, ls=(0, (2.5, 1.8)), ms=6)
T(2.84, 0.655, "proxy events", fontsize=5.9, color=C["ink2"], rotation=14)

bxs = 4.42; lens = np.array([0.20, 0.27, 0.33, 0.41, 0.48, 0.60, 0.70, 0.80]); ys = 1.47 - np.arange(8) * 0.135; bh = 0.088
arrow((bx1, 0.93), (bxs - 0.06, 0.93))
for i, (l, y) in enumerate(zip(lens, ys)):
    keep = i < 5
    ax.add_patch(Rectangle((bxs, y - bh / 2), l, bh, fc=C["meta_fill"] if keep else "white", ec=C["meta"] if keep else C["neutral"], lw=0.8,
                           hatch=None if keep else "//////", zorder=3))
ax.plot([bxs, bxs], [ys[-1] - 0.09, ys[0] + 0.09], color=C["ink"], lw=0.8, zorder=4)
T(bxs + 0.74, ys[2], r"keep $T_R$", fontsize=7, color=C["meta"], fontweight="bold")
T(bxs + 0.93, ys[6] , "defer", fontsize=7, color=C["ink2"], ha="center")
arrow((bxs, 0.33), (bxs + 0.88, 0.33), color=C["ink2"], lw=0.7, ms=6); T(bxs + 0.44, 0.23, "predicted risk", fontsize=6.6, color=C["ink2"])
T(bxs, 1.70, "Ranked target batch", fontsize=7.2, fontweight="bold", ha="left")
fs.save(fig, "fig_overview")
