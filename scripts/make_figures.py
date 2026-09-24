"""README figures, from the harness outputs and a trained model.

    pip install -e ".[plots]"
    python scripts/make_figures.py                      # published results -> out/img/
    python scripts/make_figures.py --results out/results --model out/models/learned_s0.pt
    python scripts/make_figures.py --publish            # -> docs/img/ (the README figures)

hero.gif: one test trajectory seen from the side (x, z); every few frames, the 0.5 s prediction
of each process model from the last 32 observations. forecast.png: gate.json. loop.png: loop.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

from lrn import sim  # noqa: E402
from lrn.data import H_EVAL, EpisodeSet  # noqa: E402
from lrn.model import OUT, RESULTS, default_checkpoint, load  # noqa: E402
from lrn.predict import ConstantVelocity, QuadraticFit, T, rollout  # noqa: E402
from lrn.sim import S  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "img"
# categorical slots of the validated palette, fixed per predictor (never re-cycled)
COLOR = {"learned": "#2a78d6", "cv": "#eb6834", "bal_g": "#1baf7a", "ca": "#eda100"}
LABEL = {"learned": "LeRealityNet (no g given)", "cv": "constant velocity", "bal_g": "ballistic, true g",
         "ca": "quadratic fit (g estimated)"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#fcfcfb"
BELT, FLOOR = "#c9c8c1", "#dcdbd5"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def pick_hero(ep: sim.Episodes) -> int:
    """A trajectory that flies, lands on the belt, rides it and drops off the end inside the window."""
    x_end = ep.scene[:, S["x_end"]]
    for i in range(len(ep)):
        c, p = ep.contact[i], ep.pos[i]
        air = ~c[T:T + 12].any()
        high = (p[T:T + 30, 2] - ep.scene[i, S["hz"]]).max() > 0.25
        lands = c[T + 12:T + 60].any()
        drops = (p[T + 40:150, 0] > x_end[i]).any() and (p[T:T + 40, 0] < x_end[i]).all()
        if air and high and lands and drops:
            return i
    return 0


def hero(model_path: Path, out: Path) -> None:
    dev = torch.device("cpu")
    ep = sim.simulate(2000, seed=2)
    es = EpisodeSet(ep, dev, noise_seed=202)
    i = pick_hero(ep)
    net = load(model_path, dev)
    preds = {"learned": net, "ca": QuadraticFit(), "cv": ConstantVelocity()}
    frames = list(range(T, es.frames - H_EVAL, 2))
    tt = torch.tensor(frames)
    b = es.batch(torch.full_like(tt, i), tt, H_EVAL)
    rolls = {}
    with torch.no_grad():
        for k, p in preds.items():
            m, s = rollout(p, b.hist, b.scene, H_EVAL)
            rolls[k] = (m.numpy(), None if s is None else s.numpy())
    sc = ep.scene[i]
    x_end, z_floor, hx, hz = (float(sc[S[k]]) for k in ("x_end", "z_floor", "hx", "hz"))
    truth = ep.pos[i]
    obs = es.obs[i].numpy()
    xs = truth[:, 0]
    x_lo, x_hi = min(xs.min(), -0.2) - 0.15, max(xs.max(), x_end) + 0.35
    z_hi = max(truth[:, 2].max() + 0.15, 0.4)

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=100)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.25)
    ax.add_patch(Rectangle((x_lo - 1, z_floor), x_end - x_lo + 1, -z_floor, color=BELT, lw=0))
    ax.add_patch(Rectangle((x_end, z_floor - 0.05), x_hi - x_end + 1, 0.05, color=FLOOR, lw=0))
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(z_floor - 0.05, z_hi)
    ax.set_xlabel("x (m), belt moving right")
    ax.set_ylabel("z (m)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.suptitle(f"0.5 s predictions from 32 noisy observations; hidden gravity "
                 f"{float(sc[S['g']]):.1f} m/s², belt {float(sc[S['vb']]):.2f} m/s",
                 color=INK, fontsize=10.5, x=0.07, ha="left")
    (trail,) = ax.plot([], [], color=INK, lw=1.2, alpha=0.35)
    box = Rectangle((0, 0), 2 * hx, 2 * hz, color=INK, lw=0)
    ax.add_patch(box)
    (obs_pts,) = ax.plot([], [], "o", ms=3, color=INK2, alpha=0.8)
    lines = {k: ax.plot([], [], color=COLOR[k], lw=2, solid_capstyle="round", label=LABEL[k])[0]
             for k in preds}
    ends = {k: ax.plot([], [], "o", ms=5, color=COLOR[k])[0] for k in preds}
    ell = Ellipse((0, 0), 0, 0, fill=False, ec=COLOR["learned"], lw=1.2, ls="--")
    ax.add_patch(ell)
    (future,) = ax.plot([], [], color=INK, lw=1, ls=":", label="truth, next 0.5 s")
    ax.set_aspect("auto")
    fig.legend(loc="lower center", fontsize=8.5, ncol=4, bbox_to_anchor=(0.53, 0.0))

    def draw(j):
        f = frames[j]
        trail.set_data(truth[max(0, f - 60):f + 1, 0], truth[max(0, f - 60):f + 1, 2])
        box.set_xy((truth[f, 0] - hx, truth[f, 2] - hz))
        obs_pts.set_data(obs[f - 7:f + 1, 0], obs[f - 7:f + 1, 2])
        future.set_data(truth[f:f + H_EVAL + 1, 0], truth[f:f + H_EVAL + 1, 2])
        for k in preds:
            m = rolls[k][0][j]
            path = np.vstack([truth[f], m])
            lines[k].set_data(path[:, 0], path[:, 2])
            ends[k].set_data([m[-1, 0]], [m[-1, 2]])
        s = rolls["learned"][1][j, -1]
        ell.set_center((rolls["learned"][0][j, -1, 0], rolls["learned"][0][j, -1, 2]))
        ell.width, ell.height = 2 * s[0], 2 * s[2]
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(out, writer=PillowWriter(fps=12))
    plt.close(fig)


def forecast_chart(gate: dict, out: Path) -> None:
    regimes = ["free", "landing", "bounce", "belt", "rest"]
    rows = {r["name"]: r["metrics"] for r in gate["rows"]}
    learned = [n for n in rows if n.startswith("learned_s")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=120, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.2, wspace=0.08)
    order = ["cv", "bal_g", "ca", "learned"]
    width = 0.2
    for ax, h in zip(axes, ("h8", "h30"), strict=True):
        x = np.arange(len(regimes))
        for j, k in enumerate(order):
            if k == "learned":
                vals = [np.mean([rows[n][h][r]["p50_mm"] for n in learned]) for r in regimes]
            else:
                vals = [rows[k][h][r]["p50_mm"] for r in regimes]
            ax.bar(x + (j - 1.5) * width, vals, width * 0.9, color=COLOR[k], label=LABEL[k])
        ax.set_yscale("log")
        ax.set_xticks(x, regimes)
        ax.set_title("0.133 s ahead" if h == "h8" else "0.5 s ahead", fontsize=10, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6, which="both")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("median position error (mm)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, fontsize=8.5, bbox_to_anchor=(0.07, 1.0))
    fig.savefig(out)
    plt.close(fig)


def loop_chart(loop: dict, out: Path) -> None:
    models = {m["name"]: m for m in loop["models"]}
    learned = [n for n in models if n.startswith("learned_s")]
    gaps = [int(k) for k in models["cv"]["persistence"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.2), dpi=120, gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.18, wspace=0.35)
    order = ["cv", "bal_g", "ca", "learned"]
    for k in order:
        names = learned if k == "learned" else [k]
        ident = [np.mean([models[n]["persistence"][str(K)]["all"]["identity"] for n in names]) for K in gaps]
        a1.plot([K / sim.FPS for K in gaps], ident, "-o", color=COLOR[k], lw=2, ms=6, label=LABEL[k])
    a1.set_xlabel("occlusion length (s)")
    a1.set_ylabel("identity kept")
    a1.set_ylim(0, 1.02)
    a1.set_title("Is it the same one after the gap?", fontsize=10, loc="left")
    a1.grid(color=GRID, lw=0.6)
    vals = []
    for k in order:
        names = learned if k == "learned" else [k]
        vals.append(np.mean([models[n]["surprise"]["auroc_vs_landings"] for n in names]))
    y = np.arange(len(order))[::-1]
    a2.barh(y, vals, 0.6, color=[COLOR[k] for k in order])
    a2.axvline(0.5, color=MUTED, lw=1, ls="--")
    a2.set_yticks(y, ["constant vel.", "ballistic", "quadratic fit", "LeRealityNet"])
    a2.set_xlim(0, 1.15)
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a2.text(0.52, -0.55, "chance", color=MUTED, fontsize=8, ha="left")
    a2.set_xlabel("AUROC (1 = every push more surprising)")
    a2.set_title("Surprise: pushes vs landings", fontsize=10, loc="left")
    for yi, v in zip(y, vals, strict=True):
        a2.text(v + 0.02, yi, f"{v:.2f}", va="center", color=INK2, fontsize=9)
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, fontsize=8.5, bbox_to_anchor=(0.06, 1.0))
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(default_checkpoint()), help="model of the hero animation")
    ap.add_argument("--results", default=str(RESULTS), help="folder with gate.json and loop.json")
    ap.add_argument("--publish", action="store_true", help="write docs/img/ (the README figures)")
    a = ap.parse_args()
    img = IMG if a.publish else OUT / "img"
    img.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    forecast_chart(json.loads((res / "gate.json").read_text()), img / "forecast.png")
    loop_chart(json.loads((res / "loop.json").read_text()), img / "loop.png")
    hero(Path(a.model), img / "hero.gif")
    print(f"-> {img}/hero.gif, forecast.png, loop.png (model {a.model}, results {res})")


if __name__ == "__main__":
    main()
