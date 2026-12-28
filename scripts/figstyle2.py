"""Figure style, round 3. Conventions taken from figures of published world-model papers (DreamerV3, TD-MPC2, DINO-WM,
MOPO, EfficientZero, Deep OPE benchmark): sans-serif type; one saturated colour reserved for our method and neutral greys
for baselines; values written on bars; small multiples with a shared legend; dashed labelled reference lines; shaded bands."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OURS = "#1F55D6"; OURS_L = "#C9D8F8"; G1 = "#D4D7DC"; G2 = "#AEB3BA"; G3 = "#7C828B"; INK = "#1B1D21"; INK2 = "#5B616B"; GRID = "#E7E9EC"; ORANGE = "#E08A2C"; ORANGE_L = "#F6DDBF"; TEAL = "#2FA39A"; RED = "#D2493F"
plt.rcParams.update({"font.family": "Nimbus Sans", "mathtext.fontset": "dejavusans", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.titlesize": 8, "axes.linewidth": 0.7, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "figure.dpi": 150})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "paper", "figures"); METHOD = "TwinCorr"
NAME = {"can": "Can", "lift": "Lift", "square": "Square", "liftpeg": "LiftPeg", "pokecube": "PokeCube", "pullcube": "PullCube", "tool_hang": "ToolHang", "pickcube": "PickCube", "pushcube": "PushCube", "stackcube": "StackCube", "rollball": "RollBall"}
def letter(ax, l, title="", x=0.0, y=1.04, dx=0.0):
    ax.text(x, y, l, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
    if title: ax.text(x + dx, y, title, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")
def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02); prev = os.environ.get("CFRISK_FIG_PREVIEW")
    if prev: fig.savefig(f"{prev}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
