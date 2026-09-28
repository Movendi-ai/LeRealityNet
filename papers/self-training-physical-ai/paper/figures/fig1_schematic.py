"""Figure 1 (schematic, not data): forecast error against the part of a system a twin does not model,
on the system a model learned from (a) and on a new system (b), for the ways to train.

    python papers/self-training-physical-ai/paper/figures/fig1_schematic.py   # -> fig1_schematic.png, .pdf

Illustrative shapes from the argument of sections 2, 4.1 and 6.1, revised after E1 (section 4.3); the
panels match figure 2's, which is the measurement:
- twin-trained: must identify each installation online (a cost even when the twin is exact), plus a
  bias that grows with what the twin leaves out; the same on any installation;
- self-trained: no bias on its own system and the installation built in, but the variance of learning
  from its observations, high when they are few; a specialist elsewhere;
- structured (the aim): the laws anchored to simulation, the system learned from the system; close to
  the specialist on its own system, at or below the twin elsewhere.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TWIN, SELF, STRUCT = "#2a78d6", "#d6602a", "#8a4fbf"      # the paper's palette (validated: light surface)
INK, MUTED, GRID = "#1b2130", "#586173", "#d9dee7"

x = np.linspace(0, 1, 400)
twin = 0.17 + 0.50 * x + 0.22 * x ** 2
self_many = 0.11 + 0.36 * x
self_few = 0.44 + 0.12 * x
struct_same = 0.10 + 0.33 * x
self_new = 0.95 + 0.03 * x                   # always above the twin, as in E1 (18 mm at the most complex)
struct_new = 0.16 + 0.40 * x + 0.12 * x ** 2


def crossing(a, b):
    i = int(np.argmax(a >= b))
    return x[i], a[i]


plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.25), sharey=True)

# (a) the system it learned from
a.plot(x, twin, color=TWIN, lw=1.8, label="trained on the twin")
a.plot(x, self_many, color=SELF, lw=1.8, label="self-trained on the system, many observations")
a.plot(x, self_few, color=SELF, lw=1.6, ls=(0, (4, 3)), label="self-trained on the system, few observations")
a.plot(x, struct_same, color=STRUCT, lw=1.8, label="structured (the aim): laws anchored, system self-trained")
cx, cy = crossing(twin, self_few)
a.plot([cx, cx], [0.13, cy], color=MUTED, lw=0.8, ls=":")
a.plot(cx, cy, "o", ms=5.5, mfc="white", mec=INK, mew=1.2, zorder=5)
a.annotate("with few observations,\na crossover c*", (cx, cy), xytext=(0.12, 0.72), color=INK,
           fontsize=7.5, va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.annotate("", xy=(0.025, 0.17), xytext=(0.025, 0.11),
           arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.0, shrinkA=0, shrinkB=0))
a.text(0.12, 0.012, "identifying the installation online\ncosts the twin even when it is exact",
       color=INK, fontsize=7.5, va="bottom")
xb = 0.82
a.annotate("bias: what the twin\nleaves out", (xb, 0.17 + 0.50 * xb + 0.22 * xb ** 2), xytext=(0.36, 0.86),
           color=INK, fontsize=7.5, va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a.set_title("(a) on the system it learned from", fontsize=8.5, color=INK, loc="left")

# (b) a new system
b.plot(x, twin, color=TWIN, lw=1.8)
b.plot(x, self_new, color=SELF, lw=1.8)
b.plot(x, struct_new, color=STRUCT, lw=1.8)
b.text(0.03, 0.95 - 0.03, "a specialist: its system's values and habits\ndo not hold on another installation",
       color=INK, fontsize=7.5, va="top")
xg = 0.85
b.annotate("", xy=(xg, 0.16 + 0.40 * xg + 0.12 * xg ** 2), xytext=(xg, 0.17 + 0.50 * xg + 0.22 * xg ** 2),
           arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.0, shrinkA=1, shrinkB=1))
gap = (0.16 + 0.40 * xg + 0.12 * xg ** 2 + 0.17 + 0.50 * xg + 0.22 * xg ** 2) / 2
b.annotate("what it learned about the\nunmodelled effects in general", (xg, gap), xytext=(0.97, 0.30),
           color=INK, fontsize=7.5, ha="right", va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
b.set_title("(b) on a new system", fontsize=8.5, color=INK, loc="left")

for ax in (a, b):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("complexity: the part the twin does not model  →")
a.set_ylabel("forecast error  →")
fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.14), handlelength=2.6, columnspacing=1.6)
fig.text(0.99, 0.99, "Schematic, not data", ha="right", va="top", color=MUTED, fontsize=7, style="italic")
fig.tight_layout()
out = Path(__file__).with_suffix("")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
print(f"-> {out}.png, {out}.pdf  (crossover with few observations at {cx:.2f})")
