"""Shared figure style for the paper (round 2): serif type matching the NeurIPS body font (Times clone), bold panel
titles and axis labels, colour-blind-safe semantic colours (Okabe-Ito), light fills with darker same-hue edges."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = dict(meta="#0072B2", meta_fill="#9CCBE8", ens="#D55E00", ens_fill="#F3B48C", act="#009E73", act_fill="#8FD6C1",
         dec="#7B4EA3", dec_fill="#CDB8E0", gold="#E69F00", ink="#1A1A1A", ink2="#555555", grid="#E3E3E3", neutral="#8C8C8C", neutral_fill="#D9D9D9")
plt.rcParams.update({
    "font.family": "Nimbus Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.labelweight": "bold",
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.2, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.linewidth": 0.7, "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"],
    "text.color": C["ink"], "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "figure.dpi": 150})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
NAME = {"can": "Can", "lift": "Lift", "square": "Square", "liftpeg": "LiftPeg", "pokecube": "PokeCube", "pullcube": "PullCube",
        "tool_hang": "ToolHang", "pickcube": "PickCube", "pushcube": "PushCube", "stackcube": "StackCube", "rollball": "RollBall"}


def panel(ax, letter, title, x=0.0):
    ax.set_title(f"({letter}) {title}", loc="left", x=x, pad=5)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=C["grid"], lw=0.6); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    prev = os.environ.get("CFRISK_FIG_PREVIEW")
    if prev: fig.savefig(f"{prev}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


if os.environ.get("CFRISK_FIG_STYLE") == "3":      # round 3: same look as figstyle2 (sans-serif, one accent colour for our method)
    C.update(meta="#1F55D6", meta_fill="#C9D8F8", ens="#7C828B", ens_fill="#D4D7DC", act="#AEB3BA", act_fill="#E7E9EC", ink="#1B1D21", ink2="#5B616B", grid="#E7E9EC")
    plt.rcParams.update({"font.family": "Nimbus Sans", "mathtext.fontset": "dejavusans", "axes.labelweight": "normal", "axes.titleweight": "normal", "font.size": 7.5, "axes.titlesize": 8})
