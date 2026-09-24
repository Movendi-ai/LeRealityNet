"""A simple viewer on Rerun (https://rerun.io, MIT/Apache-2.0): truth vs every predictor's rollout.

    python -m lrn.view                                 # showcase of 4 test trajectories, opens the viewer
    python -m lrn.view --save out/showcase.rrd         # write a recording instead (open with `rerun FILE`)
    python -m lrn.view --traj 3 17 42 --models out/models/learned_s0.pt

Per trajectory (laid out side by side along y): the belt block and the floor, the body's truth box
labelled with its regime, the noisy observations, the truth path ahead (dim), and from the current
frame each predictor's 0.5 s rollout; for models with a variance head the 1-sigma ellipsoid at
h = 8 (and h = 30 with --sigma30). The time series panel plots each predictor's h = 8 error; scrub the "frame" timeline.

Requires the optional extra: pip install -e ".[viz]".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import sim
from .data import H_EVAL, REGIMES, EpisodeSet
from .predict import T, Ballistic, ConstantVelocity, rollout
from .sim import S
from .train import OUT, load

SPACING = 1.6          # m between trajectories along y
HALF_W = 0.40          # m, half width of the belt and floor strips
ERR_RANGE_MM = 300     # y range of the error plot (errors above it run off the top)
TRAIL = 30             # frames of truth path shown behind the body
OBS_SHOWN = 8          # most recent observations drawn
COLORS = {"truth": (235, 235, 235), "body": (225, 170, 110), "future": (150, 150, 150), "obs": (250, 200, 40),
          "cv": (90, 140, 230), "bal_g": (240, 130, 40), "learned": (60, 200, 110),
          "learned_g": (190, 110, 230)}
EXTRA = [(230, 80, 80), (80, 210, 210), (210, 210, 80), (200, 120, 160)]
BELT, FLOOR, EDGE = (95, 100, 120), (60, 64, 72), (120, 125, 140)


def color_of(name: str, i: int) -> tuple[int, int, int]:
    for key in ("learned_g", "learned", "bal_g", "cv"):
        if name.startswith(key):
            return COLORS[key] if name in (key, f"{key}_s0") else EXTRA[i % len(EXTRA)]
    return EXTRA[i % len(EXTRA)]


def showcase(ep: sim.Episodes) -> list[int]:
    """One trajectory of each kind: long free flight, falls off the belt, bounces, rides the belt."""
    sc, pos, con = ep.scene, ep.pos, ep.contact
    height = pos[:, :, 2] - sc[:, None, S["hz"]] - np.where(
        pos[:, :, 0] < sc[:, None, S["x_end"]], 0.0, sc[:, None, S["z_floor"]])
    lifts = (con[:, :-1] & ~con[:, 1:]).sum(1)
    kinds = [height[:, :30].max(1) > 0.6,                         # long flight
             pos[:, -1, 0] > sc[:, S["x_end"]] + 0.05,              # fell off the belt end
             lifts >= 3,                                            # bounces
             con[:, T:].all(1) & (np.abs(sc[:, S["vb"]]) > 0.4)]    # rides a fast belt
    picked: list[int] = []
    for k in kinds:
        idx = [int(i) for i in np.flatnonzero(k) if i not in picked]
        if idx:
            picked.append(idx[0])
    return picked


def log_scene(rr, path: str, sc: np.ndarray, y0: float, xs: np.ndarray) -> None:
    """Belt top, the drop at its end and the floor, as thin solid slabs."""
    x_end, z_floor = float(sc[S["x_end"]]), float(sc[S["z_floor"]])
    x_lo = min(-1.5, float(xs.min()) - 0.3)
    x_hi = max(x_end + 1.0, float(xs.max()) + 0.3)
    rr.log(f"{path}/belt", rr.Boxes3D(centers=[((x_lo + x_end) / 2, y0, -0.005)],
                                     half_sizes=[((x_end - x_lo) / 2, HALF_W, 0.005)],
                                     colors=[BELT], fill_mode="solid"), static=True)
    rr.log(f"{path}/belt_end", rr.Boxes3D(centers=[(x_end - 0.005, y0, z_floor / 2)],
                                         half_sizes=[(0.005, HALF_W, -z_floor / 2)],
                                         colors=[EDGE], fill_mode="solid"), static=True)
    rr.log(f"{path}/floor", rr.Boxes3D(centers=[((x_end + x_hi) / 2, y0, z_floor - 0.005)],
                                      half_sizes=[((x_hi - x_end) / 2, HALF_W, 0.005)],
                                      colors=[FLOOR], fill_mode="solid"), static=True)
    if sc[S["vb"]] > 0:
        rr.log(f"{path}/belt_dir", rr.Arrows3D(origins=[(x_end - 0.6, y0 - HALF_W + 0.05, 0.002)],
                                               vectors=[(0.5 * float(sc[S["vb"]]), 0, 0)],
                                               colors=[(220, 220, 240)]), static=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", type=int, nargs="*", help="test trajectory ids (default: showcase)")
    ap.add_argument("--models", nargs="*",
                    help="checkpoints (default: out/models/learned_s0.pt and learned_g_s0.pt if present)")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--sigma30", action="store_true",
                    help="also draw the 1-sigma ellipsoid at h = 30 (metres wide today: under-confident)")
    ap.add_argument("--save", help="write an .rrd recording instead of opening the viewer")
    a = ap.parse_args()

    import rerun as rr
    import rerun.blueprint as rrb

    dev = torch.device("cpu")
    ep = sim.simulate(a.n_test, seed=2)          # the gate's test set and observation noise
    es = EpisodeSet(ep, dev, noise_seed=202)
    trajs = a.traj or showcase(ep)
    paths = ([Path(p) for p in a.models] if a.models is not None else
             [p for p in (OUT / "models" / "learned_s0.pt", OUT / "models" / "learned_g_s0.pt") if p.exists()])
    preds = [ConstantVelocity(), Ballistic()]
    names = ["cv", "bal_g"]
    for p in paths:
        preds.append(load(p, dev))
        names.append(p.stem)

    rr.init("lerealitynet")
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/world", name="world", eye_controls=rrb.EyeControls3D(
                position=(-1.2, -1.6, 1.1), look_target=(0.6, SPACING * 1.2, -0.1), eye_up=(0, 0, 1))),
            rrb.Vertical(rrb.TimeSeriesView(origin="/error_h8_mm", name="error at h = 8 (mm)",
                                            axis_y=rrb.ScalarAxis(range=(0, ERR_RANGE_MM))),
                         rrb.TextDocumentView(origin="/info", name="trajectories"),
                         row_shares=[2, 1]),
            column_shares=[3, 1]),
        rrb.TimePanel(state="collapsed"), rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"))
    if a.save:
        rr.save(a.save, default_blueprint=blueprint)
    else:
        rr.spawn(default_blueprint=blueprint)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    frames = es.frames
    sig_h = [7, H_EVAL - 1] if a.sigma30 else [7]
    lo, hi = T - 1, frames - 1 - H_EVAL
    info = ["| slot | test id | g m/s² | belt m/s | restitution | friction |", "|---|---|---|---|---|---|"]

    for slot, tid in enumerate(trajs):
        y0 = slot * SPACING
        off = np.array([0.0, y0, 0.0], np.float32)
        sc = ep.scene[tid]
        root = f"world/traj_{slot}"
        log_scene(rr, f"{root}/scene", sc, y0, ep.pos[tid, :, 0])
        for i, name in enumerate(names):
            rr.log(f"error_h8_mm/traj_{slot}/{name}",
                   rr.SeriesLines(colors=[color_of(name, i)], names=[name]), static=True)
        info.append(f"| {slot} | {tid} | {sc[S['g']]:.2f} | {sc[S['vb']]:.2f} | {sc[S['e']]:.2f} | "
                    f"{sc[S['mu']]:.2f} |")

        # every prediction of this trajectory in one batch per predictor
        tt = torch.arange(lo, hi + 1)
        b = es.batch(torch.full_like(tt, tid), tt, H_EVAL)
        regime = es.regime(torch.full_like(tt, tid), tt, 8).numpy()
        rolls = {}
        with torch.no_grad():
            for name, pred in zip(names, preds):
                mean, sig = rollout(pred, b.hist, b.scene, H_EVAL)
                rolls[name] = (mean.numpy() + off, None if sig is None else sig.numpy())
        future = b.future.numpy()

        truth = ep.pos[tid] + off
        obs = es.obs[tid].numpy() + off
        half = sc[[S["hx"], S["hy"], S["hz"]]]
        for f in range(frames):
            rr.set_time("frame", sequence=f)
            k = f - lo
            label = REGIMES[regime[k]] if 0 <= k < len(regime) else ""
            rr.log(f"{root}/truth", rr.Boxes3D(centers=[truth[f]], half_sizes=[half], fill_mode="solid",
                                               colors=[COLORS["body"]], labels=[label]))
            rr.log(f"{root}/trail", rr.LineStrips3D([truth[max(0, f - TRAIL):f + 1]],
                                                    colors=[COLORS["truth"]], radii=0.003))
            rr.log(f"{root}/obs", rr.Points3D(obs[max(0, f - OBS_SHOWN + 1):f + 1],
                                              colors=[COLORS["obs"]], radii=0.006))
            if not 0 <= k < len(regime):
                rr.log(f"{root}/pred", rr.Clear(recursive=True))
                rr.log(f"{root}/future", rr.Clear(recursive=False))
                continue
            rr.log(f"{root}/future", rr.LineStrips3D([np.vstack([truth[f], future[k] + off])],
                                                     colors=[COLORS["future"]], radii=0.002))
            for i, name in enumerate(names):
                mean, sig = rolls[name]
                col = color_of(name, i)
                rr.log(f"{root}/pred/{name}/path", rr.LineStrips3D([np.vstack([truth[f], mean[k]])],
                                                                   colors=[col], radii=0.004))
                if sig is not None:
                    rr.log(f"{root}/pred/{name}/sigma", rr.Ellipsoids3D(
                        centers=mean[k, sig_h], half_sizes=sig[k, sig_h],
                        colors=[col], fill_mode="majorwireframe"))
                err = float(np.linalg.norm(mean[k, 7] - off - future[k, 7])) * 1e3
                rr.log(f"error_h8_mm/traj_{slot}/{name}", rr.Scalars(err))

    rr.log("info", rr.TextDocument("\n".join(info) + "\n\nSlots are laid out along +y, "
                                   f"{SPACING:g} m apart. Hidden per trajectory: g, belt speed, "
                                   "restitution, friction (the network never sees them).",
                                   media_type=rr.MediaType.MARKDOWN), static=True)
    if a.save:
        print(f"-> {a.save}  (open with: rerun {a.save})")


if __name__ == "__main__":
    main()
