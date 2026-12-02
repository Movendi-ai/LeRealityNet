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


def _rot(q: np.ndarray) -> np.ndarray:
    """(n, 4) unit quaternions (real part first) -> (n, 3, 3) rotation matrices."""
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


CORNERS = HALF * np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)


def simulate_tumbling(n: int, seed: int = 0, frames: int = FRAMES, substeps: int = 20, iters: int = 8,
                      e: float = E_RIG, mu: float = MU_RIG, rest_dv: float = 0.1) -> sim.Episodes:
    """The twin that tumbles (E7): a solid cube of the rig's size as a rigid body (its inertia
    isotropic, so no gyroscopic term) thrown in any orientation, spinning about any axis, onto a
    still table, with contacts at its corners resolved by accumulated, clamped sequential impulses
    (restitution e above an
    approach speed of rest_dv, Coulomb friction mu) and penetration removed after each substep.
    Launches as `simulate_tosses`, with the spin the training tosses show: 1.5-6.5 rad/s about a
    random axis. -> Episodes (centres, contact with the table, the scene; omega the angular velocity)
    and, as .quat, the orientations (n, frames, 4)."""
    rng = np.random.default_rng(seed + 70000)
    p = np.stack([rng.uniform(-0.35, 0.35, n), rng.uniform(-0.35, 0.35, n), rng.uniform(0.11, 0.17, n)], 1)
    ang, speed = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.6, 1.4, n)
    v = np.stack([speed * np.cos(ang), speed * np.sin(ang), rng.uniform(-0.35, 0.25, n)], 1)
    axis = rng.normal(size=(n, 3))
    w = axis / np.linalg.norm(axis, axis=1, keepdims=True) * rng.uniform(1.5, 6.5, n)[:, None]
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    p[:, 2] = np.maximum(p[:, 2], lowest_point(q) + 0.005)            # clear of the table at launch
    pos, quat, omega, contact = tumble(p, v, w, q, frames, substeps, iters, e, mu, rest_dv)
    sc = np.repeat(scene()[None], n, axis=0)
    ep = sim.Episodes(pos=pos, contact=contact, scene=sc, kick_frame=np.full(n, -1),
                      kick_dv=np.zeros((n, 3), np.float32), omega=omega)
    ep.quat = quat
    return ep


TOUCH_TEMP = 0.002            # m: the softmin's temperature over the corners' heights (E8)


def touch_offset(q: np.ndarray) -> np.ndarray:
    """(..., 4) orientations (real part first) -> (..., 3) where the cube will touch (E8): the offset
    from its centre to its lowest corners, a softmin over the eight corners' heights (temperature
    TOUCH_TEMP), in the world frame, divided by the half-width. The same under the cube's symmetries,
    and continuous: face down (0, 0, -1), on an edge the edge's middle."""
    q = np.asarray(q, np.float64)
    flat = q.reshape(-1, 4) / np.linalg.norm(q.reshape(-1, 4), axis=1, keepdims=True)
    c = np.einsum("nij,kj->nki", _rot(flat), CORNERS)                   # (n, 8, 3)
    z = c[..., 2]
    w = np.exp(-(z - z.min(1, keepdims=True)) / TOUCH_TEMP)
    w /= w.sum(1, keepdims=True)
    off = (w[..., None] * c).sum(1) / HALF
    return off.reshape(*q.shape[:-1], 3).astype(np.float32)


def tumble(p: np.ndarray, v: np.ndarray, w: np.ndarray, q: np.ndarray, frames: int, substeps: int = 20,
           iters: int = 8, e: float = E_RIG, mu: float = MU_RIG, rest_dv: float = 0.1):
    """The tumbling cube's integrator (`simulate_tumbling`) from given states: centres p (n, 3) m,
    velocities v (n, 3) m/s, angular velocities w (n, 3) rad/s in the world frame, orientations q
    (n, 4), real part first. The arrays are copied. -> pos, quat, omega (n, frames, ...) and contact
    (n, frames), each frame after one model step."""
    p, v, w, q = (np.array(x, np.float64) for x in (p, v, w, q))
    n = len(p)
    inv_i = 1.5 / HALF ** 2                                          # 1 / (2/3 m H^2), m = 1
    dt = DT / substeps
    pos = np.empty((n, frames, 3), np.float32)
    quat = np.empty((n, frames, 4), np.float32)
    omega = np.empty((n, frames, 3), np.float32)
    contact = np.zeros((n, frames), bool)
    zhat = np.array([0.0, 0.0, 1.0])
    for f in range(frames):
        for _ in range(substeps):
            v[:, 2] -= G * dt
            r_all = np.einsum("nij,kj->nki", _rot(q), CORNERS)            # (n, 8, 3) corner offsets
            touching = (p[:, None, 2] + r_all[..., 2]) < 1e-4
            contact[:, f] |= touching.any(1)
            vn0 = (v[:, None] + np.cross(w[:, None], r_all))[..., 2]        # approach speeds
            target = np.where(touching & (vn0 < -rest_dv), -e * vn0, 0.0)
            pn = np.zeros((n, 8))                                          # accumulated impulses
            pt = np.zeros((n, 8, 3))
            for _ in range(iters):
                for k in np.flatnonzero(touching.any(0)):
                    on = touching[:, k]
                    r = r_all[:, k]
                    vel = v + np.cross(w, r)
                    rn = np.cross(r, zhat)
                    dn = (target[:, k] - vel[:, 2]) / (1 + inv_i * (rn * rn).sum(1))
                    new_pn = np.where(on, np.maximum(pn[:, k] + dn, 0.0), 0.0)
                    imp = (new_pn - pn[:, k])[:, None] * zhat
                    pn[:, k] = new_pn
                    v += imp
                    w += inv_i * np.cross(r, imp)
                    vel = v + np.cross(w, r)                               # friction, in the plane
                    vt = vel.copy()
                    vt[:, 2] = 0.0
                    # the plane's effective mass: 1 + I^-1 |r x t|^2, at most 1 + I^-1 |r|^2
                    kt = 1 + inv_i * (r[:, 2] ** 2 + 0.5 * (r[:, 0] ** 2 + r[:, 1] ** 2))
                    want = pt[:, k] - vt / kt[:, None]
                    cap = (mu * pn[:, k])[:, None]
                    norm = np.linalg.norm(want, axis=1, keepdims=True)
                    new_pt = np.where(norm > cap, want * cap / np.maximum(norm, 1e-12), want)
                    new_pt[~on] = 0.0
                    imp = new_pt - pt[:, k]
                    pt[:, k] = new_pt
                    v += imp
                    w += inv_i * np.cross(r, imp)
            p += v * dt
            wq = np.concatenate([np.zeros((n, 1)), w], 1)                  # dq/dt = 0.5 (0, w) * q
            a0, a1, a2, a3 = wq.T
            b0, b1, b2, b3 = q.T
            dq = np.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                           a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], 1)
            q += 0.5 * dt * dq
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            p[:, 2] = np.maximum(p[:, 2], lowest_point(q))                 # no penetration
        pos[:, f], quat[:, f], omega[:, f] = p, q, w
    return pos, quat, omega, contact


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
