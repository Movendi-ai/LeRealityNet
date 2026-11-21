"""Identify-and-keep: each body's gravity, identified from its own free flights, kept for its track.

    python -m lrn.identify                     # -> out/results/ (needs the twins in out/models/)

The twins are not shipped (the pre-registered test was negative, docs/design.md); train them with
    python -m lrn.train --world v1 --actions --train-kicks 0.5 --g-given --tag v3_actions_g_s0  # 1, 2
    python -m lrn.identify --publish           # -> results/identify.json, docs/results_identify.md

Most windows of the gate's "bounce" regime are bodies sliding off the end of the belt and falling.
Their error is gravity, which the 32 frames before the fall do not show. Most bodies showed it
earlier, in their own first drop or throw, and a parabola fitted to a free flight gives g to about
0.3 % (median). The release's memory does not keep it (docs/design.md).

Identification, from observations only:
- a frame is airborne if the observed centre is more than AIR above the known support (the scene's
  geometry: belt top or floor, and the body's half-height);
- an airborne run is cut at bounces: while one parabola does not fit it (residual rms above
  SPLIT_RMS x the sensor noise), it is split at its lowest point, one frame trimmed on each side;
- each free flight of at least MIN_RUN frames gives g and its variance (least squares); flights are
  combined by inverse variance. A flight still going counts with the frames seen so far.
- g is identified once its relative standard deviation is below REL_SD.

The hybrid: while a body's g is identified, the loop runs the g-given twin with that value (before,
the twin is fed G_PRIOR, the middle of the simulator's range, and not used); the forecast comes from
the twin if g is identified at that frame, else from the release.

Scored: the gate's test windows (world v1, 2000 trajectories, seed 2, noise 202, 100k windows, seed
2024), each forecast 0.5 s ahead from the loop's own state at the window's last frame, the loop
running from frame 0 with every frame observed. By regime: the release, the hybrid, and the twin
given the true g (a reference row: it reads hidden physics).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

import numpy as np
import torch

from . import sim
from .data import REGIMES, EpisodeSet
from .loop import Tracker
from .model import OUT, RELEASE, load, output_paths
from .predict import DT, SIGMA_OBS, T, height_above_support

AIR = 0.005          # m above the support: airborne
MIN_RUN = 10         # frames of free flight for a fit
SPLIT_RMS = 2.0      # x SIGMA_OBS: one parabola does not fit, the run holds a bounce
REL_SD = 0.05        # g is identified below this relative standard deviation
G_PRIOR = 13.0       # m/s^2, fed to the twin before g is identified (simulator range 1-25)
H = 30               # forecast horizon (0.5 s)
Q_SCALE = 2.0        # the release's loop noise scale
TWINS = OUT / "models"          # not shipped: the test was negative (docs/design.md)
ROOT = OUT.parent


def _design(n: int, curvature: float) -> np.ndarray:
    tt = np.arange(n) * DT
    return np.stack([np.ones(n), tt, curvature * tt * tt], 1)


def _rms(z: np.ndarray) -> float:
    A = _design(len(z), 1.0)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return float(np.sqrt(np.mean((A @ coef - z) ** 2)))


def flights(z: np.ndarray, a: int, b: int) -> list[tuple[int, int]]:
    """Free flights inside the airborne run z[a:b]: split at the lowest point while one parabola does
    not fit."""
    if b - a < MIN_RUN:
        return []
    if _rms(z[a:b]) < SPLIT_RMS * SIGMA_OBS:
        return [(a, b)]
    k = a + 1 + int(np.argmin(z[a + 1:b - 1]))
    return flights(z, a, k - 1) + flights(z, k + 2, b)


def fit_g(z: np.ndarray) -> tuple[float, float]:
    """g and its variance from one free flight (z = c0 + c1 t - g t^2 / 2)."""
    A = _design(len(z), -0.5)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return float(coef[2]), float(SIGMA_OBS ** 2 * np.linalg.inv(A.T @ A)[2, 2])


def gravity_track(obs: torch.Tensor, scene: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """One trajectory: obs (F, 3), scene (C,). -> g (F,) and its relative sd (F,), each frame using the
    observations up to that frame only (nan / inf before any flight)."""
    F = len(obs)
    air = (height_above_support(obs, scene[None].expand(F, -1)) > AIR).numpy()
    z = obs[:, 2].numpy().astype(np.float64)
    g_out, sd_out = np.full(F, np.nan), np.full(F, np.inf)
    num = den = 0.0                                 # flights of runs that have ended
    start = None

    def add(a: int, b: int) -> tuple[float, float]:
        sn = sd = 0.0
        for x, y in flights(z, a, b):
            g, v = fit_g(z[x:y])
            sn, sd = sn + g / v, sd + 1 / v
        return sn, sd

    for f in range(F):
        if air[f] and start is None:
            start = f
        elif not air[f] and start is not None:      # the run start .. f-1 has ended: trim both ends
            n_, d_ = add(start + 1, f - 1)
            num, den = num + n_, den + d_
            start = None
        cn, cd = add(start + 1, f + 1) if start is not None else (0.0, 0.0)   # the run so far
        tn, td = num + cn, den + cd
        if td > 0:
            g = tn / td
            g_out[f], sd_out[f] = g, np.sqrt(1 / td) / max(abs(g), 0.1)
    return g_out, sd_out


def gravity_all(es: EpisodeSet) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, F) identified g (G_PRIOR where not identified) and a mask of where it is identified."""
    g = np.full((es.n, es.frames), G_PRIOR)
    ok = np.zeros((es.n, es.frames), bool)
    for i in range(es.n):
        gi, sd = gravity_track(es.obs[i].cpu(), es.scene[i].cpu())
        ok[i] = np.isfinite(gi) & (sd < REL_SD)
        g[i, ok[i]] = gi[ok[i]]
    return torch.from_numpy(g).float(), torch.from_numpy(ok)


STATE = ("p", "v", "P00", "P01", "P11", "hist", "h", "last_action")


def loop_forecasts(pred, es: EpisodeSet, g_feed: torch.Tensor | None = None) -> torch.Tensor:
    """Run the loop over every trajectory from frame 0, every frame observed; from each frame t,
    forecast H frames ahead from a copy of the loop's own state. -> (n, F, 3), the position forecast
    for frame t + H (zeros where t + H is past the end). g_feed (n, F): the g the scene shows the
    model at each frame (a g-given model); None keeps the scene's own."""
    n, F = es.n, es.frames
    scene = es.scene.clone()
    gi = sim.S["g"]
    if g_feed is not None:
        scene[:, gi] = g_feed[:, T - 1]
    trk = Tracker(pred, es.obs[:, :T], scene, Q_SCALE, 1.0)
    seen = torch.ones(n, dtype=torch.bool)
    unseen = torch.zeros(n, dtype=torch.bool)
    out = torch.zeros(n, F, 3)
    with torch.no_grad():
        for f in range(T - 1, F - H):
            if f >= T:
                if g_feed is not None:
                    trk.scene[:, gi] = g_feed[:, f]
                trk.predict()
                trk.correct(es.obs[:, f], seen)
            snap = {k: getattr(trk, k).clone() for k in STATE if hasattr(trk, k)}
            for _ in range(H):
                trk.predict()
                trk.correct(trk.p, unseen)
            out[:, f] = trk.p
            for k, v in snap.items():
                setattr(trk, k, v)
    return out


def score(fc: torch.Tensor, es: EpisodeSet, traj: torch.Tensor, t: torch.Tensor, reg: torch.Tensor,
          extra: dict[str, torch.Tensor] | None = None) -> dict:
    err = (fc[traj, t] - es.pos[traj, t + H]).norm(dim=-1) * 1e3
    rows = {}
    masks = {"all": torch.ones_like(reg, dtype=torch.bool)}
    masks |= {r: reg == REGIMES.index(r) for r in REGIMES}
    masks |= extra or {}
    for name, m in masks.items():
        if m.any():
            rows[name] = {"n": int(m.sum()), "p50_mm": err[m].median().item(),
                          "p90_mm": err[m].quantile(0.9).item()}
    return rows


def results_md(rep: dict) -> str:
    regs = list(rep["rows"][0]["metrics"])
    L = ["# Identify-and-keep gravity", "",
         f"Generated by `python -m lrn.identify` ({rep['date']}); every number is from "
         "`results/identify.json`. World v1 test set (2000 trajectories, sim seed 2, noise seed 202), "
         f"the gate's {rep['n_windows']} windows; each forecast {H / sim.FPS:.1f} s ahead from the loop's "
         "own state, the loop running from frame 0 with every frame observed. \"bounce\" windows start on "
         "a support and are airborne later: mostly bodies falling off the end of the belt. \"bounce, g "
         "identified\": those where the body's gravity was identified from its own flights by then "
         f"({rep['identified_bounce']:.0%}). The hybrid runs the g-given twin with the identified g when "
         "there is one, else the release. The twin given the true g reads hidden physics: a reference "
         "row, not a candidate.", "",
         f"Identified g, relative error over identified frames: median {rep['g_rel_err_p50']:.4f}, "
         f"p90 {rep['g_rel_err_p90']:.4f}.", "",
         "## Position error at 0.5 s, p50 / p90 mm", "",
         "| predictor | " + " | ".join(f"{r} (n={rep['rows'][0]['metrics'][r]['n']})" for r in regs) + " |",
         "|---|" + "---|" * len(regs)]
    for row in rep["rows"]:
        m = row["metrics"]
        L.append(f"| {row['name']} | " + " | ".join(f"{m[r]['p50_mm']:.1f} / {m[r]['p90_mm']:.1f}"
                                                   for r in regs) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--windows", type=int, default=100000)
    ap.add_argument("--twins", default=str(TWINS), help="directory of v3_actions_g_s{seed}.pt")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")
    es = EpisodeSet(sim.simulate(a.n_test, seed=2, world="v1"), dev, noise_seed=202)
    traj, t = es.sample_index(a.windows, torch.Generator().manual_seed(2024))
    reg = es.regime(traj, t, H)
    g_id, ok = gravity_all(es)
    gt = es.scene[:, sim.S["g"]][:, None].expand(-1, es.frames)
    rel = ((g_id - gt) / gt).abs()[ok]
    bounce = reg == REGIMES.index("bounce")
    extra = {"bounce, g identified": bounce & ok[traj, t], "bounce, not identified": bounce & ~ok[traj, t]}
    print(f"g identified on {ok.float().mean():.0%} of frames; rel error median {rel.median():.4f}, "
          f"p90 {rel.quantile(0.9):.4f}; bounce windows identified {extra['bounce, g identified'].sum()}"
          f" / {bounce.sum()}", flush=True)
    rows = []
    for s in a.seeds:
        rel_net = load(RELEASE / f"v3_actions_s{s}.pt", dev)
        twin = load(Path(a.twins) / f"v3_actions_g_s{s}.pt", dev)
        f_rel = loop_forecasts(rel_net, es)
        f_twin = loop_forecasts(twin, es, g_id)
        f_true = loop_forecasts(twin, es)
        f_hyb = torch.where(ok[:, :, None], f_twin, f_rel)
        for name, fc in ((f"v3_actions_s{s}", f_rel), (f"hybrid_s{s}", f_hyb),
                         (f"v3_actions_g_s{s} (true g)", f_true)):
            m = score(fc, es, traj, t, reg, extra)
            rows.append({"name": name, "metrics": m})
            print(f"{name:>28}: " + " | ".join(f"{k} {v['p50_mm']:.1f}" for k, v in m.items()), flush=True)
    rep = {"harness": "lrn.identify", "date": _dt.datetime.now().isoformat(timespec="minutes"),
           "n_traj": a.n_test, "n_windows": a.windows,
           "settings": {"air_m": AIR, "min_run": MIN_RUN, "split_rms": SPLIT_RMS, "rel_sd": REL_SD,
                        "g_prior": G_PRIOR, "q_scale": Q_SCALE, "horizon": H},
           "identified_frames": ok.float().mean().item(),
           "identified_bounce": (extra["bounce, g identified"].sum() / bounce.sum()).item(),
           "g_rel_err_p50": rel.median().item(), "g_rel_err_p90": rel.quantile(0.9).item(),
           "rows": rows}
    js, md = output_paths(a.publish, "identify")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(ROOT)}, {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
