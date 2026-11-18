"""Real cube tosses with ground truth (E6): the ContactNets dataset, and a twin of its rig.

    python -m lrn.toss PATH/TO/contact-nets     # statistics of the tosses, and of the twin's

The dataset (DAIR lab, University of Pennsylvania; github.com/DAIRLab/contact-nets, BSD-3-Clause; not
distributed with LeRealityNet: clone that repository and pass its path) holds 570 tosses of a 10.48 cm
acrylic cube onto a wooden table, tracked with AprilTags at 148 Hz. Each toss is a (1, T, 19) tensor in
units of the cube's half-width: position (3), orientation quaternion with the real part first (4),
velocity (3), angular velocity (3) and a control input that is always zero (6).

`load` resamples the positions to the model's 60 Hz, keeps the orientation (the nearest tracked
frame), marks the frames that hold an impact, and fixes the split. `simulate_tosses` is the twin a
designer would build with this repository's simulator: boxes of the cube's size thrown onto a still
table with the rig's measured restitution and friction. The simulator's boxes do not tumble.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import sim
from .sim import DT, S

HALF = 0.0524                 # m: the cube's half-width (the dataset's unit of length)
TOSS_DT = 1 / 148             # s: the tracking rate
IMPACT_DV = 0.25              # m/s: a jump in tracked velocity between two frames that marks an impact
FRAMES = 180                  # model frames (3 s at 60 Hz) every toss is padded to
# the rig's gravity, restitution and friction (the values the dataset's analytic model uses)
G, E_RIG, MU_RIG = 9.81, 0.125, 0.18


def split(i: int) -> str:
    """Fixed before any model saw the data (E6): test i % 7 == 0, validation i % 7 == 1, training the rest."""
    return "test" if i % 7 == 0 else "val" if i % 7 == 1 else "train"


def lowest_point(q: np.ndarray) -> np.ndarray:
    """(..., 4) orientations (real part first) -> (...,) how far the cube's lowest corner is below its
    centre (m): HALF * (|R20| + |R21| + |R22|), the third row of the rotation matrix."""
    w, x, y, z = (q[..., k] for k in range(4))
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return HALF * (np.abs(r20) + np.abs(r21) + np.abs(r22))


def scene() -> np.ndarray:
    """The scene vector every toss is seen with: a box of the cube's size, a still table everywhere
    (the support's end far away), no rails. The physics columns hold the rig's values (for the twin);
    a model reads only the geometry."""
    sc = np.zeros(len(sim.SCENE_COLS), np.float32)
    sc[S["x_end"]], sc[S["z_floor"]] = 5.0, -0.5
    sc[S["hx"]] = sc[S["hy"]] = sc[S["hz"]] = HALF
    sc[S["g"]], sc[S["vb"]], sc[S["e"]], sc[S["mu"]] = G, 0.0, E_RIG, MU_RIG
    sc[S["shape"]] = 0.0
    return sc


def load(root: str | Path) -> dict:
    """-> the tosses at 60 Hz, padded to FRAMES: pos (N, F, 3) m, seen (N, F), quat (N, F, 4),
    impact (N, F) (an impact between the previous model frame and this one), length (N,), split (N,)."""
    files = sorted((Path(root) / "data" / "tosses_processed").glob("*.pt"), key=lambda f: int(f.stem))
    n = len(files)
    pos = np.zeros((n, FRAMES, 3), np.float32)
    quat = np.zeros((n, FRAMES, 4), np.float32)
    seen = np.zeros((n, FRAMES), bool)
    impact = np.zeros((n, FRAMES), bool)
    length = np.zeros(n, int)
    for i, f in enumerate(files):
        x = torch.load(f, map_location="cpu", weights_only=True)[0].double().numpy()
        t = np.arange(len(x)) * TOSS_DT
        m = min(int(t[-1] / DT) + 1, FRAMES)
        tm = np.arange(m) * DT
        for a in range(3):
            pos[i, :m, a] = np.interp(tm, t, x[:, a] * HALF)
        quat[i, :m] = x[np.clip(np.rint(tm / TOSS_DT).astype(int), 0, len(x) - 1), 3:7]
        pos[i, m:], quat[i, m:] = pos[i, m - 1], quat[i, m - 1]
        seen[i, :m], length[i] = True, m
        dv = np.linalg.norm(np.diff(x[:, 7:10], axis=0), axis=1) * HALF
        for k in np.flatnonzero(dv > IMPACT_DV):
            j = int(np.ceil(t[k + 1] / DT))
            if j < m:
                impact[i, j] = True
    return {"pos": pos, "seen": seen, "quat": quat, "impact": impact, "length": length,
            "split": np.array([split(i) for i in range(n)]), "depth": lowest_point(quat).astype(np.float32)}


def simulate_tosses(n: int, seed: int = 0, frames: int = FRAMES) -> sim.Episodes:
    """The twin: boxes of the cube's size released 0.11-0.17 m above a still table at 0.6-1.4 m/s in
    any horizontal direction (0.35 m/s up or down at most), spinning about the vertical up to 4 rad/s,
    with the rig's gravity, restitution and friction (world v1's rotating boxes; they do not tumble)."""
    rng = np.random.default_rng(seed + 60000)
    sc = np.repeat(scene()[None].astype(np.float64), n, axis=0)
    p = np.stack([rng.uniform(-0.35, 0.35, n), rng.uniform(-0.35, 0.35, n), rng.uniform(0.11, 0.17, n)], 1)
    ang, speed = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.6, 1.4, n)
    v = np.stack([speed * np.cos(ang), speed * np.sin(ang), rng.uniform(-0.35, 0.25, n)], 1)
    w = np.zeros((n, 3))
    w[:, 2] = rng.uniform(-4.0, 4.0, n)
    yaw = rng.uniform(0, 2 * np.pi, n)
    return sim._integrate(p, v, sc, frames, np.full(n, -1), np.zeros((n, 3)), w, yaw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="a clone of github.com/DAIRLab/contact-nets")
    a = ap.parse_args()
    d = load(a.root)
    for part in ("train", "val", "test"):
        k = d["split"] == part
        print(f"{part}: {k.sum()} tosses, {d['length'][k].mean() / 60:.2f} s on average, "
              f"{d['impact'][k].sum(1).mean():.1f} impacts per toss")
    ep = simulate_tosses(200, seed=0)
    bounces = (np.diff(ep.contact.astype(int), axis=1) == 1).sum(1)
    print(f"twin: 200 tosses, {bounces.mean():.1f} landings per toss, resting height "
          f"{np.median(ep.pos[:, -1, 2]):.4f} m (the cube's half-width {HALF} m)")


if __name__ == "__main__":
    main()
