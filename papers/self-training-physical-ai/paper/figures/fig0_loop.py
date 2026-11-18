"""Figure (LeRealityNet's loop, a diagram): the Kalman filter with a learned process model, per object,
every frame; and the two training signals the same loop gives.

    python papers/self-training-physical-ai/paper/figures/fig0_loop.py   # -> fig0_loop.png, .pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

TWIN, SELF, STRUCT = "#2a78d6", "#d6602a", "#8a4fbf"      # the paper's palette
INK, MUTED, GRID = "#1b2130", "#586173", "#d9dee7"

plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8.5, "text.color": INK})
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.set_xlim(-0.05, 10.45)
ax.set_ylim(-0.45, 4.0)
ax.axis("off")


def box(x, y, w, h, title, body, edge=INK, face="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.1,
                                ec=edge, fc=face))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=edge)
    ax.text(x + w / 2, y + h - 0.5, body, ha="center", va="top", fontsize=7.0, color=INK, linespacing=1.3)


def arrow(a, b, text="", color=INK, dx=0.0, dy=0.08, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, lw=1.1, color=color,
                                 linestyle=ls))
    if text:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, text, ha="center", va="bottom",
                fontsize=7.0, color=color)


W, H = 2.25, 1.45
box(0.0, 2.3, W, H, "observe", "fused stereo point clouds:\neach object's centre z,\nor nothing (hidden)", edge=MUTED)
box(2.75, 2.3, W, H, "compare", "innovation y = z - p;\nits normalized square\nis the surprise", edge=SELF)
box(5.5, 2.3, W, H, "correct", "Kalman update of\nposition, velocity\nand covariance")
box(5.5, 0.25, W, H, "remember", "a memory h of 64 numbers,\nupdated by a GRU from\ny, velocity, geometry",
    edge=STRUCT)
box(2.75, 0.25, W, H, "predict", "the kinematics integrate\np and v with the model's\nacceleration and its sigma",
    edge=TWIN)
box(8.35, 0.25, 2.05, 3.5, "train", "in this loop, by\nthe likelihood of\n\nthe truth\n(in simulation)\n\n"
    "or of the next\nobservation\n(self-training:\nno labels)", edge=INK, face="#f5f7fb")

arrow((2.25, 3.0), (2.75, 3.0), "z")
arrow((5.0, 3.0), (5.5, 3.0), "y")
arrow((6.62, 2.3), (6.62, 1.7))
arrow((5.5, 0.95), (5.0, 0.95), "h", color=STRUCT)
arrow((3.87, 1.7), (3.87, 2.3), "forecast p, P", color=TWIN, dx=0.62, dy=-0.1)
ax.text(3.87, -0.35, "the process model: LatentNet, 45k parameters", ha="center", va="bottom", fontsize=7.0,
        color=TWIN)
arrow((7.75, 0.95), (8.35, 0.95), color=MUTED, ls="--")
arrow((7.75, 3.0), (8.35, 3.0), color=MUTED, ls="--")

out = Path(__file__).with_suffix("")
fig.savefig(f"{out}.pdf", bbox_inches="tight")
fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
print(f"-> {out}.pdf, .png")
