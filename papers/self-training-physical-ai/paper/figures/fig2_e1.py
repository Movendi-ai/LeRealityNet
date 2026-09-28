"""Figure 2 (data): E1, the twin against self-training with ground truth (section 4.3).

    python papers/self-training-physical-ai/paper/figures/fig2_e1.py   # -> fig2_e1.png, .pdf

Reads results/e1.json (lrn.e1): per arm and strength of the effects the twin does not model, the 0.5 s
forecast median error against the truth, in the loop at 30 fps on noisy observations; the mean of the
two seeds, their range as a bar. Panels as in figure 1: the installations each model was trained on
(held-out trajectories), and four installations none of them saw.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
TWIN, SELF, STRUCT, ORACLE = "#2a78d6", "#d6602a", "#8a4fbf", "#4a5260"
INK, MUTED, GRID = "#1b2130", "#586173", "#d9dee7"
ARMS = [("twin", "trained on the twin (v3)", TWIN, "-"),
        ("self", "self-trained on the system's observations", SELF, "-"),
        ("anchored", "anchored: the twin, self-trained on the system", STRUCT, "-"),
        ("oracle", "oracle: trained on the system with ground truth", ORACLE, (0, (4, 3)))]

rows = json.loads((ROOT / "results" / "e1.json").read_text())["rows"].values()
strengths = sorted({r["strength"] for r in rows})

plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
for ax, key, title in ((axes[0], "same system", "(a) on the installations it learned from"),
                       (axes[1], "new system", "(b) on new installations")):
    for arm, label, col, ls in ARMS:
        vals = [[r[key]["truth_p50_mm"] for r in rows if r["arm"] == arm and r["strength"] == s]
                for s in strengths]
        mean = np.array([np.mean(v) for v in vals])
        lo = mean - np.array([min(v) for v in vals])
        hi = np.array([max(v) for v in vals]) - mean
        ax.errorbar(strengths, mean, yerr=[lo, hi], color=col, ls=ls, lw=1.6, marker="o", ms=4.5,
                    mfc=col, mec="white", mew=1.2, capsize=0, elinewidth=1.2, label=label)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("strength of the effects the twin does not model")
    ax.set_xticks(strengths)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("0.5 s forecast error against the truth, p50 (mm)")
axes[0].set_ylim(0, 72)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.15), handlelength=2.6, columnspacing=1.6)
fig.tight_layout()
out = Path(__file__).with_suffix("")
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
print(f"-> {out}.png, {out}.pdf")
