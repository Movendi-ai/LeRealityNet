"""Figure 3 (data): E1b, the observation budget (section 5.3).

    python papers/self-training-physical-ai/paper/figures/fig3_e1b.py   # -> fig3_e1b.png, .pdf

Reads results/e1b.json and uses lrn.e1.e1b_paired, the statistic E1b's decision rule is decided on:
self-training's error minus the twin's on the system it learned from, per track (mean of 2 seeds),
the median over tracks and its 95 % bootstrap interval. Negative: self-training is better. Each
simulated trajectory is 3 s, so a budget of n trajectories per installation is n x 3 s of motion.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from lrn.e1 import E1B_BUDGETS, e1b_paired  # noqa: E402

# the self-training hue: the paper orange for no hidden effects, darker for the strongest (validated)
LOW, HIGH = "#d6602a", "#8a3312"
TWIN, INK, MUTED, GRID = "#2a78d6", "#1b2130", "#586173", "#d9dee7"
REAL_RIG = 90                                # about 4.5 minutes of one installation / 3 s (an indication only)

rep = json.loads((ROOT / "results" / "e1b.json").read_text())
plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(5.2, 3.35))
ax.axhline(0, color=TWIN, lw=1.6)
ax.text(1150, 0.35, "the twin", color=INK, fontsize=7.5, va="bottom", ha="right")
ax.text(24, 2.9, "the twin is better", color=MUTED, fontsize=7.5, va="center")
ax.text(1150, -9.9, "self-training is better", color=MUTED, fontsize=7.5, va="center", ha="right")
for st, col, mk, label in ((0.0, LOW, "o", "no hidden effects (strength 0)"),
                           (1.5, HIGH, "s", "the strongest hidden effects (strength 1.5)")):
    d = np.array([e1b_paired(rep, st, b) for b in E1B_BUDGETS])
    ax.errorbar(E1B_BUDGETS, d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], color=col, lw=1.6,
                marker=mk, ms=5, mfc=col, mec="white", mew=1.2, capsize=0, elinewidth=1.4, label=label)
    cross = next(b for b, row in zip(E1B_BUDGETS, d, strict=True) if row[2] < 0)
    y = d[list(E1B_BUDGETS).index(cross), 0]
    ax.annotate(f"crossover:\n{cross} trajectories\n({cross * 3 / 60:g} min of motion)", (cross, y),
                xytext=(cross * 1.1, y - 2.0) if st == 0 else (34, -8.2), color=INK,
                fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.axvline(REAL_RIG, color=MUTED, lw=0.8, ls=":")
ax.text(REAL_RIG * 1.04, 3.3, "the real rig's budget: one\ninstallation, about 4.5 min\n(an indication, not a test)",
        color=MUTED, fontsize=7, va="top")
ax.set_xscale("log")
ax.set_xticks(list(E1B_BUDGETS))
ax.set_xticklabels([f"{b}\n{b * 3 / 60:g} min" for b in E1B_BUDGETS])
ax.set_xlim(22, 1250)
ax.set_ylim(-10.5, 3.8)
ax.set_xlabel("observed trajectories per installation (minutes of motion)")
ax.set_ylabel("self-training minus the twin (mm)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False, fontsize=7.5)
fig.tight_layout()
out = Path(__file__).with_suffix("")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
print(f"-> {out}.png, {out}.pdf")
