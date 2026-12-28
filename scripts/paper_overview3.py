"""Figure 1, round 3 (teaser): simulator thumbnails of the tasks, the cross-task pipeline, and the headline result.
Layout conventions follow overview figures of world-model papers (DINO-WM, V-JEPA 2, iVideoGPT): real task images,
rounded pastel modules, left-to-right flow, headline bars with the method in the accent colour."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import figstyle2 as fs
from figstyle2 import plt, ROOT, OURS, OURS_L, G1, G2, G3, INK, INK2, METHOD
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image
W, H = 7.0, 2.3; fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(fontsize=7, ha="center", va="center", color=INK), **k})
def thumb(key, x, y, sz, ec=INK2, lw=0.6):
    im = Image.open(f"{ROOT}/paper/figures/thumbs/{key}.png").convert("RGB"); w, h = im.size
    if key not in ("lift", "can", "square", "tool_hang"): im = im.crop((int(0.14 * w), int(0.22 * h), int(0.86 * w), int(0.94 * h)))
    im = im.resize((240, 240), Image.LANCZOS); ax.imshow(np.asarray(im), extent=(x, x + sz, y, y + sz), zorder=3, aspect="auto"); ax.add_patch(Rectangle((x, y), sz, sz, fill=False, ec=ec, lw=lw, zorder=4))
def box(x, y, w, h, fc, ec, lw=0.9, r=0.06):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=2))
def arrow(p, q, color=INK, lw=1.0, cs="arc3", ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=3, connectionstyle=cs))
# ---- source tasks
T(0.06, 2.19, "a", fontsize=9.5, fontweight="bold", ha="left"); T(0.21, 2.19, "Source tasks: simulator replay gives twin outcomes", fontsize=8, ha="left")
SRC = ["lift", "square", "tool_hang", "pickcube", "pushcube", "stackcube", "pullcube", "pokecube", "liftpeg", "rollball"]; sz = 0.43; gap = 0.035; x0 = 0.08
for i, k in enumerate(SRC): thumb(k, x0 + (i % 5) * (sz + gap), 1.56 - (i // 5) * (sz + gap), sz)
xr = x0 + 5 * (sz + gap) - gap
T(x0, 0.99, "restore a logged state, execute $a'$, observe $Y(a')$", fontsize=6.6, ha="left", color=INK2)
# ---- target task
T(0.21, 0.78, "Target task: factual logs only", fontsize=8, ha="left"); thumb("can", x0, 0.10, 0.55, ec=OURS, lw=1.2)
box(0.86, 0.17, 0.82, 0.42, "#EEF0F3", G3); T(1.27, 0.445, "World model", fontsize=7, fontweight="bold"); T(1.27, 0.30, "ensemble", fontsize=6.3, color=INK2)
arrow((0.65, 0.38), (0.85, 0.38)); arrow((1.69, 0.38), (1.93, 0.38))
T(1.97, 0.50, r"two estimates  $\hat g,\ \hat g_O$", fontsize=6.6, ha="left"); T(1.97, 0.36, "ensemble spread of the gain", fontsize=6.6, ha="left"); T(1.97, 0.22, "scale-free reliability ratios", fontsize=6.6, ha="left")
# ---- corrector
bx, by, bw, bh = 3.52, 0.62, 1.08, 1.08; box(bx, by, bw, bh, "#E4ECFC", OURS, lw=1.2)
T(bx + bw / 2, by + 0.80, METHOD, fontsize=9, fontweight="bold", color=OURS); T(bx + bw / 2, by + 0.57, "cross-task corrector", fontsize=6.6); T(bx + bw / 2, by + 0.38, r"$x \;\mapsto\; g/s$", fontsize=8); T(bx + bw / 2, by + 0.19, "boosted trees, robust loss", fontsize=6.0, color=INK2)
arrow((xr + 0.06, 1.42), (bx - 0.02, 1.42)); T((xr + bx) / 2 + 0.02, 1.53, "inputs $x$ + twin gains $g$", fontsize=6.6); T((xr + bx) / 2 + 0.02, 1.31, "train", fontsize=6.6, style="italic", color=INK2)
arrow((3.30, 0.36), (bx + 0.30, by - 0.02), cs="angle,angleA=0,angleB=90,rad=4"); T(3.60, 0.25, "inputs $x$ only", fontsize=6.6, ha="left"); T(3.60, 0.11, "apply", fontsize=6.6, style="italic", color=INK2, ha="left")
arrow((bx + bw + 0.03, by + bh / 2), (bx + bw + 0.36, by + bh / 2), color=OURS, lw=1.3); T(bx + bw + 0.22, by + bh / 2 - 0.15, "corrected", fontsize=6.4, color=OURS, fontweight="bold"); T(bx + bw + 0.22, by + bh / 2 - 0.27, "gain", fontsize=6.4, color=OURS, fontweight="bold")
# ---- headline result
F = [json.loads(l) for l in open(f"{ROOT}/results/final4_gain.jsonl")][-1]["per_task"]; M = lambda k: np.mean([np.mean(F[t]["ope_" + k]) for t in F])
bxs = fig.add_axes([5.30 / W, 0.40 / H, 1.60 / W, 1.52 / H]); rows = [("Model prediction", M("goi"), G1), ("Residual reuse", M("gh"), G2), ("Best learned baseline", M("signed"), G3), (f"{METHOD} (ours)", M("method"), OURS)]; y = np.arange(4)[::-1]
bxs.barh(y, [r[1] for r in rows], 0.74, color=[r[2] for r in rows], zorder=3)
for yi, (nm, v, c) in zip(y, rows):
    inside = v > 0.25
    if inside: bxs.text(0.008, yi, nm, va="center", ha="left", fontsize=6.6, color=INK, zorder=5); bxs.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=6.8, color=INK)
    else: bxs.text(v + 0.008, yi + 0.17, nm, va="center", ha="left", fontsize=6.6, color=OURS if c == OURS else INK, fontweight="bold" if c == OURS else "normal"); bxs.text(v + 0.008, yi - 0.19, f"{v:.3f}", va="center", ha="left", fontsize=6.8, color=OURS if c == OURS else INK, fontweight="bold" if c == OURS else "normal")
bxs.set_yticks([]); bxs.set_xlim(0, 0.45); bxs.set_xticks([0, 0.2, 0.4]); bxs.set_xlabel("Error of mean gain  (↓)", fontsize=7); fs.grid(bxs, "x")
T(5.16, 2.19, "b", fontsize=9.5, fontweight="bold", ha="left"); T(5.31, 2.19, "Held-out seeds, 11 tasks", fontsize=8, ha="left")
fs.save(fig, "fig_teaser")
