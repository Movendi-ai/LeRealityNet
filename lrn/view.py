"""A simple viewer on Rerun (https://rerun.io, MIT/Apache-2.0): truth vs every predictor's rollout.

    python -m lrn.view                                 # showcase of 4 test trajectories, opens the viewer
    python -m lrn.view --save out/showcase.rrd         # write a recording instead (open with `rerun FILE`)
    python -m lrn.view --traj 3 17 42 --models out/models/learned_s0.pt

Per trajectory (laid out side by side along y): the belt block and the floor, the body's truth box
labelled with its regime, the noisy observations, the truth path ahead (dim), and from the current
frame each predictor's 0.5 s rollout; for models with a variance head the 1-sigma ellipsoid at
h = 8 (and h = 30 with --sigma30). The time series panel plots each predictor's h = 8 error;
scrub the "frame" timeline.

Requires the optional extra: pip install -e ".[viz]".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import sim
from .data import H_EVAL, REGIMES, EpisodeSet
from .model import CHECKPOINTS, OUT, RELEASE, RESULTS, default_checkpoint, load
from .predict import Ballistic, ConstantVelocity, QuadraticFit, T, rollout
from .sim import S

SPACING = 1.6          # m between trajectories along y
HALF_W = 0.40          # m, half width of the belt and floor strips
ERR_RANGE_MM = 300     # y range of the error plot (errors above it run off the top)
TRAIL = 30             # frames of truth path shown behind the body
OBS_SHOWN = 8          # most recent observations drawn
COLORS = {"truth": (235, 235, 235), "body": (225, 170, 110), "future": (150, 150, 150), "obs": (250, 200, 40),
          "cv": (90, 140, 230), "bal_g": (240, 130, 40), "ca": (230, 80, 80), "learned": (60, 200, 110),
          "learned_g": (190, 110, 230)}
EXTRA = [(230, 80, 80), (80, 210, 210), (210, 210, 80), (200, 120, 160)]
BELT, FLOOR, EDGE = (95, 100, 120), (60, 64, 72), (120, 125, 140)


def color_of(name: str, i: int) -> tuple[int, int, int]:
    for key in ("learned_g", "learned", "bal_g", "ca", "cv"):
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


def log_body(rr, path: str, center, half, shape: float, yaw: float, color, label: str = "",
             fill: str = "solid") -> None:
    """A body as the world has it: a sphere, or a box turned by its heading about z."""
    if shape == 1:
        rr.log(path, rr.Ellipsoids3D(centers=[center], half_sizes=[(half[2],) * 3], fill_mode=fill,
                                     colors=[color], labels=[label]))
    else:
        turn = rr.RotationAxisAngle(axis=(0, 0, 1), angle=float(yaw))
        rr.log(path, rr.Boxes3D(centers=[center], half_sizes=[half], fill_mode=fill, colors=[color],
                                labels=[label], rotation_axis_angles=[turn]))


def log_scene(rr, path: str, sc: np.ndarray, y0: float, xs: np.ndarray) -> None:
    """Belt top, the drop at its end and the floor, as thin solid slabs; guide rails (world v1)."""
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
    if sc[S["rail_w"]] > 0:
        rw, rh = float(sc[S["rail_w"]]), float(sc[S["rail_h"]])
        rr.log(f"{path}/rails", rr.Boxes3D(centers=[((x_lo + x_end) / 2, y0 + s * (rw + 0.005), rh / 2)
                                                    for s in (1, -1)],
                                           half_sizes=[((x_end - x_lo) / 2, 0.005, rh / 2)] * 2,
                                           colors=[EDGE], fill_mode="solid"), static=True)
    if sc[S["vb"]] > 0:
        rr.log(f"{path}/belt_dir", rr.Arrows3D(origins=[(x_end - 0.6, y0 - HALF_W + 0.05, 0.002)],
                                               vectors=[(0.5 * float(sc[S["vb"]]), 0, 0)],
                                               colors=[(220, 220, 240)]), static=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", type=int, nargs="*", help="test trajectory ids (default: showcase)")
    ap.add_argument("--models", nargs="*",
                    help="checkpoints (default: out/models/learned_s0.pt and learned_g_s0.pt if present, "
                         "else the shipped release)")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--sigma30", action="store_true",
                    help="also draw the 1-sigma ellipsoid at h = 30 (conservative: 1-sigma coverage 0.88)")
    ap.add_argument("--save", help="write an .rrd recording instead of opening the viewer")
    ap.add_argument("--multi", action="store_true",
                    help="several bodies per scene, unlabeled observations: identity through occlusion")
    ap.add_argument("--groups", type=int, default=300, help="--multi: scenes to search")
    ap.add_argument("--scenes", type=int, default=3, help="--multi: scenes to show")
    ap.add_argument("--world", default="v0", choices=sim.WORLDS,
                    help="v1: rolling spheres, spinning boxes, guide rails")
    a = ap.parse_args()
    if a.multi:
        main_multi(a)
        return

    import rerun as rr
    import rerun.blueprint as rrb

    dev = torch.device("cpu")
    ep = sim.simulate(a.n_test, seed=2, world=a.world)   # the gate's test set and observation noise
    es = EpisodeSet(ep, dev, noise_seed=202)
    trajs = a.traj or showcase(ep)
    if a.models is not None:
        paths = [Path(p) for p in a.models]
    else:                           # your seed-0 models if trained, else the shipped release's
        if (OUT / "models" / "learned_s0.pt").exists():
            paths = [p for p in (OUT / "models" / "learned_s0.pt", OUT / "models" / "learned_g_s0.pt")
                     if p.exists()]
        else:                       # the release, and the v2.1 ceiling (gravity given)
            paths = [RELEASE / "v3_actions_s0.pt", CHECKPOINTS.parent / "v2.1" / "learned_g_s0.pt"]
    print("models:", ", ".join(str(p) for p in paths), flush=True)
    preds = [ConstantVelocity(), Ballistic(), QuadraticFit()]
    names = ["cv", "bal_g", "ca"]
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
        rrb.TimePanel(state="expanded"), rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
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
            for name, pred in zip(names, preds, strict=True):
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
            yaw = float(ep.yaw[tid, f]) if ep.yaw is not None else 0.0
            log_body(rr, f"{root}/truth", truth[f], half, float(sc[S["shape"]]), yaw, COLORS["body"], label)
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


BODY_COLORS = [(42, 120, 214), (235, 104, 52), (27, 175, 122), (237, 161, 0)]   # palette slots 1-4
MULTI_SPACING = 1.0
RING_MAX = 0.10          # m: a lost track's belief grows without bound; the ring is capped for legibility


def main_multi(a) -> None:
    """Several bodies, unlabeled observations: each scene twice, tracked by constant velocity and by
    the learned model. Truth boxes wear their body's color (wireframe while hidden); a track is a
    sphere in the color of the body whose observation it holds, inside a ring of its own color, so an
    identity swap is a sphere whose color differs from its ring."""
    import json

    import rerun as rr
    import rerun.blueprint as rrb

    from .multi import ELIMINATE, IMPULSE, K_BODIES, track, visibility

    dev = torch.device("cpu")
    ep = sim.simulate_groups(a.groups, K_BODIES, seed=2, world=a.world)
    es = EpisodeSet(ep, dev, noise_seed=202)
    vis = visibility(es.n, es.frames, seed=7)
    model = Path(a.models[0]) if a.models else default_checkpoint()
    print("model:", model, flush=True)
    tuned = {}                      # your lrn.loop run if any, else the published one
    for loop_json in (OUT / "results" / "loop.json", RESULTS / "loop.json"):
        if loop_json.exists():
            tuned = {m["name"]: m["tuned"] for m in json.loads(loop_json.read_text())["models"]}
            break
    rows = [("constant velocity", ConstantVelocity(), {"q_scale": 1.0, "sigma_a": tuned.get("cv", 10.0)}),
            ("LeRealityNet", load(model, dev), {"q_scale": tuned.get(model.stem, 2.0), "sigma_a": 1.0})]
    # the tuned scales come from results/loop.json when you ran it; else defaults (x2 for v2.1, 10 for cv)
    res = [track(pred, es, vis, K_BODIES, states=True, impulse=IMPULSE,
                 eliminate=ELIMINATE, **kw) for _, pred, kw in rows]
    own = torch.arange(es.n) % K_BODIES

    def swaps(r):
        t = r["took"][:, T:]
        return ((t >= 0) & (t != own[:, None])).reshape(a.groups, -1).sum(1)

    gap = swaps(res[0]) - swaps(res[1])
    scenes = gap.argsort(descending=True)[:a.scenes].tolist()

    rr.init("lerealitynet_multi")
    blueprint = rrb.Blueprint(
        rrb.Horizontal(rrb.Spatial3DView(
            origin="/world", name="world", eye_controls=rrb.EyeControls3D(
                position=(-2.2, -1.4, 1.6), look_target=(0.3, MULTI_SPACING * (a.scenes - 0.5), -0.2),
                eye_up=(0, 0, 1))),
            rrb.TextDocumentView(origin="/info", name="how to read"), column_shares=[4, 1]),
        rrb.TimePanel(state="expanded"), rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"))
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        rr.save(a.save, default_blueprint=blueprint)
    else:
        rr.spawn(default_blueprint=blueprint)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    k = K_BODIES
    for si, g in enumerate(scenes):
        ids = list(range(g * k, g * k + k))
        for ri, (label, _, _) in enumerate(rows):
            y0 = (si * len(rows) + ri) * MULTI_SPACING
            root = f"world/scene_{si}/{'cv' if ri == 0 else 'learned'}"
            off = np.array([0.0, y0, 0.0], np.float32)
            log_scene(rr, f"{root}/scene", ep.scene[ids[0]], y0, ep.pos[ids][:, :, 0].ravel())
            x_lo = min(-1.5, float(ep.pos[ids][:, :, 0].min()) - 0.3)
            rr.log(f"{root}/name", rr.Points3D([(x_lo, y0, 0.05)], radii=0.001, labels=[label],
                                               show_labels=True), static=True)
            r = res[ri]
            held = [-1] * k
            for f in range(es.frames):
                rr.set_time("frame", sequence=f)
                for j, i in enumerate(ids):
                    half = ep.scene[i][[S["hx"], S["hy"], S["hz"]]]
                    seen = bool(vis[i, f])
                    yaw = float(ep.yaw[i, f]) if ep.yaw is not None else 0.0
                    log_body(rr, f"{root}/body_{j}", ep.pos[i, f] + off, half, float(ep.scene[i, S["shape"]]),
                             yaw, BODY_COLORS[j], fill="solid" if seen else "majorwireframe")
                    if f < T:
                        continue
                    t = int(r["took"][i, f])
                    if t >= 0:
                        held[j] = t
                    c = BODY_COLORS[held[j]] if held[j] >= 0 else (160, 160, 160)
                    m = r["means"][i, f].numpy() + off
                    sd = np.sqrt(r["pvars"][i, f].numpy())
                    if m[2] < float(ep.scene[i, S["z_floor"]]) - 0.1 or abs(m[1] - y0) > 1.0:
                        rr.log(f"{root}/track_{j}", rr.Clear(recursive=True))   # lost, left the scene
                        continue
                    rr.log(f"{root}/track_{j}/estimate", rr.Points3D([m], colors=[c], radii=0.012))
                    rr.log(f"{root}/track_{j}/ring", rr.Ellipsoids3D(
                        centers=[m], half_sizes=[np.clip(2 * sd, 0.02, RING_MAX)], colors=[BODY_COLORS[j]],
                        fill_mode="majorwireframe"))
                obs = [es.obs[i, f].numpy() + off for i in ids if vis[i, f]]
                rr.log(f"{root}/observations", rr.Points3D(obs, colors=[(90, 90, 90)], radii=0.005))
    rr.log("info", rr.TextDocument(
        "Each scene appears twice: tracked with **constant velocity**, and with **LeRealityNet** as the "
        "process model. Everything else is identical.\n\n"
        "- **Boxes**: the true bodies, solid while visible, wireframe while hidden.\n"
        "- **Grey dots**: the observations, which carry no label.\n"
        "- **Rings**: each track's belief (2-sigma, capped at 10 cm), in the color of the body it "
        "should follow. A lost track that leaves the scene is no longer drawn.\n"
        "- **Spheres**: the track's estimate, in the color of the body it currently holds.\n\n"
        "A sphere whose color differs from its ring is an **identity swap**.",
        media_type=rr.MediaType.MARKDOWN), static=True)
    if a.save:
        print(f"-> {a.save}  (open with: rerun {a.save})")


if __name__ == "__main__":
    main()
