"""Figure 1 (schematic, not data): forecast error on the real system against the part of the system a
twin does not model, for the three ways to train.

    python papers/self-training-physical-ai/paper/figures/fig1_schematic.py   # -> fig1_schematic.png, .pdf

The curves are illustrative shapes from the argument in section 4.1 and 6.1, not fits:
- twin-trained: the laws exactly (no variance), plus a bias that grows with what the twin leaves out;
- self-trained: no bias, but the variance of learning the laws and the system from few observations,
  lower with more observations;
- structured: the laws from simulation (no variance), the system from the system (the variance of a
  small part only).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TWIN, SELF, STRUCT = "#2a78d6", "#d6602a", "#8a4fbf"      # the paper's palette (validated: light surface)
INK, MUTED, GRID = "#1b2130", "#586173", "#d9dee7"

x = np.linspace(0, 1, 400)
twin = 0.08 + 0.62 * x + 0.30 * x ** 2
self_n = 0.46 + 0.14 * x
self_4n = 0.29 + 0.08 * x
struct = 0.08 + 0.16 * x + 0.04 * x ** 2


def crossing(a, b):
    i = int(np.argmax(a >= b))
    return x[i], a[i]


plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.plot(x, twin, color=TWIN, lw=2.2, label="trained on the twin")
ax.plot(x, self_n, color=SELF, lw=2.2, label="self-trained on the system")
ax.plot(x, self_4n, color=SELF, lw=1.6, ls=(0, (4, 3)), label="self-trained, 4 times more observations")
ax.plot(x, struct, color=STRUCT, lw=2.2, label="structured: laws from simulation, system from the system")

cx, cy = crossing(twin, self_n)
cx4, cy4 = crossing(twin, self_4n)
for px, py in ((cx, cy), (cx4, cy4)):
    ax.plot([px, px], [0, py], color=MUTED, lw=0.8, ls=":")
    ax.plot(px, py, "o", ms=7, mfc="white", mec=INK, mew=1.2, zorder=5)
ax.annotate("crossover c*", (cx, cy), xytext=(cx + 0.05, cy - 0.13), color=INK, fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("", xy=(cx4 + 0.01, 0.035), xytext=(cx - 0.01, 0.035),
            arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.0))
ax.text((cx + cx4) / 2, 0.055, "more observations", ha="center", va="bottom", color=MUTED, fontsize=8.5)

# the mechanisms, on the curves they explain
xb = 0.78
ax.annotate("bias: what the twin leaves out,\nwhich more twin data\ncannot remove",
            (xb, 0.08 + 0.62 * xb + 0.30 * xb ** 2), xytext=(0.30, 0.82), color=INK, fontsize=8.5, va="top",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.text(0.02, 0.46 + 0.05, "variance: the laws and the system\nlearned from few observations", color=INK,
        fontsize=8.5, va="bottom")
xs = 0.98
ax.text(xs, 0.08 + 0.16 * xs + 0.04 * xs ** 2 - 0.06, "the variance of a small\nsystem part only", color=INK,
        fontsize=8.5, ha="right", va="top")

# which of the two unstructured ways wins, either side of the crossover
ax.plot([cx, cx], [cy, 1.1], color=GRID, lw=1.0, ls=":", zorder=0)
ax.text(cx / 2, 1.06, "simple system: the twin wins", ha="center", va="center", color=MUTED, fontsize=9)
ax.text((1 + cx) / 2, 1.06, "complex system: self-training wins", ha="center", va="center", color=MUTED,
        fontsize=9)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.1)
ax.set_xticks([])
ax.set_yticks([])
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlabel("complexity of the system: the part the twin does not model  →")
ax.set_ylabel("forecast error on the real system  →")
ax.legend(loc="upper center", frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.1), ncol=2,
          handlelength=2.6, columnspacing=1.6)
ax.text(1.0, 1.0, "Schematic, not data", transform=ax.transAxes, ha="right", va="bottom", color=MUTED,
        fontsize=8, style="italic")
out = Path(__file__).with_suffix("")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
print(f"-> {out}.png, {out}.pdf  (crossover at {cx:.2f}, {cx4:.2f} with 4x the observations)")
