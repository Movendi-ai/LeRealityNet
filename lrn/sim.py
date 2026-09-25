"""The miniature world: boxes falling, bouncing and riding a belt that ends in a drop to the floor.

Two worlds share this code. World v0 (the benchmark v0 world, unchanged): boxes, translation only.
World v1 adds rotation and guide rails: half the bodies are spheres that ROLL (friction at the
contact point spins them up, a rolling sphere keeps the speed it has relative to the belt, and
rolling resistance slowly brings it to the belt's); boxes spin about the vertical axis (a yaw rate
that friction torque damps in contact; the spin does not change the box's path); half the belts run
between two guide rails that bodies bounce off (a real conveyor's channel). One body per trajectory,
bodies never touch each other. The
physical parameters are hidden: gravity g in 1..25 m/s^2 (deliberately not 9.81, so it must be
inferred), the belt speed, restitution and friction are drawn per trajectory and never given to the
network (except g in the "g given" ceiling row).

World frame: z up, the belt top is the plane z = 0 for x < x_end, moving at +vb along x; past
x_end the floor is at z_floor < 0, at rest. The belt block is a wall for a body on the floor.
Integration at 240 Hz (4 substeps per 60 Hz frame).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 60
DT = 1.0 / FPS
SUBSTEPS = 4

# columns of the per-trajectory scene array (world v1, all 0 in world v0: shape 0 box, 1 sphere of
# radius hz; crr the rolling resistance of a sphere; rail_w the half-width of the belt's channel
# between guide rails, 0 without rails; rail_h the rails' height)
SCENE_COLS = ("x_end", "z_floor", "hx", "hy", "hz", "g", "vb", "e", "mu", "shape", "crr", "rail_w", "rail_h")
GEOMETRY = ("x_end", "z_floor", "hx", "hy", "hz", "shape", "rail_w", "rail_h")   # what a model may read
WORLDS = ("v0", "v1")
S = {name: i for i, name in enumerate(SCENE_COLS)}

REST_VZ = 0.15  # m/s: a bounce slower than this is absorbed (the body settles)


@dataclass
class Episodes:
    pos: np.ndarray      # (N, F, 3) float32, truth centre, m
    contact: np.ndarray  # (N, F) bool, touched a support during the frame (f-1, f]
    scene: np.ndarray    # (N, len(SCENE_COLS)) float32
    kick_frame: np.ndarray | None = None  # (N,) int, frame of an unphysical push (-1: none)
    kick_dv: np.ndarray | None = None     # (N, 3) float32, the push (m/s)
    yaw: np.ndarray | None = None         # (N, F) float32, box heading about z, rad (world v1)
    omega: np.ndarray | None = None       # (N, F, 3) float32, angular velocity, rad/s (world v1)

    def __len__(self) -> int:
        return len(self.pos)


def support_z(x: np.ndarray, scene: np.ndarray) -> np.ndarray:
    return np.where(x < scene[:, S["x_end"]], 0.0, scene[:, S["z_floor"]])


def sample_scene(n: int, rng: np.random.Generator,
                 mu_range: tuple[float, float] = (0.2, 0.8)) -> np.ndarray:
    sc = np.zeros((n, len(SCENE_COLS)), np.float64)
    sc[:, S["x_end"]] = rng.uniform(0.3, 1.5, n)
    sc[:, S["z_floor"]] = rng.uniform(-0.8, -0.2, n)
    for k in ("hx", "hy", "hz"):                      # half extents: parts 2-8 cm per side
        sc[:, S[k]] = rng.uniform(0.01, 0.04, n)
    sc[:, S["g"]] = rng.uniform(1.0, 25.0, n)
    sc[:, S["vb"]] = rng.uniform(0.0, 0.8, n)
    sc[:, S["e"]] = rng.uniform(0.1, 0.7, n)
    lo, hi = mu_range
    sc[:, S["mu"]] = rng.uniform(max(lo, 0.2), hi, n)
    if lo < 0.2:          # half the scenes slippery, log-uniform in lo .. 0.2 (own generator)
        srng = np.random.default_rng(7777)
        slip = srng.random(n) < 0.5
        sc[slip, S["mu"]] = np.exp(srng.uniform(np.log(lo), np.log(0.2), slip.sum()))
    return sc


def sample_initial(scene: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Three launch modes: dropped (60 %), resting on the belt (25 %), thrown (15 %)."""
    n = len(scene)
    x_end, hz, vb = scene[:, S["x_end"]], scene[:, S["hz"]], scene[:, S["vb"]]
    mode = rng.choice(3, n, p=[0.60, 0.25, 0.15])
    p = np.zeros((n, 3))
    v = np.zeros((n, 3))
    p[:, 0] = rng.uniform(-1.0, x_end - 0.05)
    p[:, 1] = rng.uniform(-0.2, 0.2, n)
    rest, throw = mode == 1, mode == 2
    p[:, 2] = hz + np.where(rest, 0.0, rng.uniform(0.02, 1.0, n))
    # drops: mostly vertical; throws: mostly along the belt (a conveyor, not a pitch)
    v[:, 0] = rng.normal(0.0, 0.3, n)
    v[:, 1] = rng.normal(0.0, 0.15, n)
    v[:, 2] = rng.uniform(-1.0, 1.5, n)
    v[rest] = 0.0
    v[rest, 0] = vb[rest]
    v[throw, 0] = rng.normal(0.0, 2.0, throw.sum())
    v[throw, 1] = rng.normal(0.0, 0.3, throw.sum())
    v[throw, 2] = rng.uniform(0.5, 4.0, throw.sum())
    return p, v


def step(p: np.ndarray, v: np.ndarray, scene: np.ndarray, dts: float, w: np.ndarray | None = None,
         yaw: np.ndarray | None = None) -> np.ndarray:
    """One substep in place; returns the contact flag. w (N, 3) and yaw (N,): the angular state
    (world v1); without them, bodies do not rotate (world v0)."""
    g, hz, e, mu = (scene[:, S[k]] for k in ("g", "hz", "e", "mu"))
    x_end, vb = scene[:, S["x_end"]], scene[:, S["vb"]]

    # the belt block is a wall for a body that was ALREADY below the belt top (on the floor side);
    # tested on the pre-move height, so a body landing on the belt is never mistaken for one
    below_top = (p[:, 2] - hz) < -1e-3
    y_before = p[:, 1].copy() if w is not None else None
    v[:, 2] -= g * dts
    p += v * dts
    hit_wall = below_top & (p[:, 0] < x_end)
    p[hit_wall, 0] = x_end[hit_wall]
    v[hit_wall, 0] = np.abs(v[hit_wall, 0]) * e[hit_wall]

    s = support_z(p[:, 0], scene)
    contact = (p[:, 2] - hz) <= s
    if contact.any():
        c = contact
        p[c, 2] = s[c] + hz[c]
        down = c & (v[:, 2] < 0)
        v[down, 2] = -e[down] * v[down, 2]
        v[c & (v[:, 2] < REST_VZ), 2] = 0.0
        # Coulomb friction toward the surface velocity (belt: +vb along x, floor: 0)
        u = np.where(p[:, 0] < x_end, vb, 0.0)
        if w is None:
            rel = v[:, :2].copy()
            rel[:, 0] -= u
            speed = np.linalg.norm(rel, axis=1)
            dv = np.minimum(speed, mu * g * dts)
            scale = np.where(speed > 1e-9, dv / np.maximum(speed, 1e-9), 0.0)
            v[c, :2] -= rel[c] * scale[c, None]
        else:
            _contact_rotation(v, w, scene, u, c, dts)
    if w is not None:
        yaw += w[:, 2] * dts
        _rails(p, v, scene, yaw, y_before)
    return contact


def _rails(p: np.ndarray, v: np.ndarray, scene: np.ndarray, yaw: np.ndarray, y_before: np.ndarray) -> None:
    """Guide rails (world v1): walls at y = +-rail_w along the belt, rail_h high. A body inside the
    channel (its centre between the rails before this substep) whose bottom is below the rails' top
    and whose side crosses a rail is put back against it, its sideways velocity reflected with the
    restitution e. A body outside the channel (it went over a rail) is not held by it."""
    rw, rh = scene[:, S["rail_w"]], scene[:, S["rail_h"]]
    hx, hy, hz = scene[:, S["hx"]], scene[:, S["hy"]], scene[:, S["hz"]]
    side = np.where(scene[:, S["shape"]] == 1, hz, np.abs(hx * np.sin(yaw)) + np.abs(hy * np.cos(yaw)))
    live = (rw > 0) & (p[:, 0] < scene[:, S["x_end"]]) & (p[:, 2] - hz < rh) & (np.abs(y_before) < rw)
    e = scene[:, S["e"]]
    for sgn in (1.0, -1.0):
        hit = live & (sgn * p[:, 1] + side > rw) & (sgn * v[:, 1] > 0)
        p[hit, 1] = sgn * (rw[hit] - side[hit])
        v[hit, 1] = -e[hit] * v[hit, 1]


def _contact_rotation(v: np.ndarray, w: np.ndarray, scene: np.ndarray, u: np.ndarray, c: np.ndarray,
                      dts: float) -> None:
    """Friction for rotating bodies in contact (c), in place.
    Sphere (radius r = hz, solid, I = 2/5 m r^2): the contact point moves at v + w x (0, 0, -r) =
    (vx - r wy, vy + r wx). Friction acts against its slip relative to the surface; an impulse
    changes the centre velocity by dv and the slip by 3.5 dv (1 + m r^2 / I), and spins the sphere by
    (5 / 2r) (dvy, -dvx). Once rolling (no slip), rolling resistance crr g slows the sphere's motion
    relative to the surface, keeping it rolling.
    Box: the centre's friction is v0's; the yaw rate decays under the friction torque of a uniformly
    loaded footprint, mu g r_avg / k^2 (k^2 = (hx^2 + hy^2) / 3, r_avg = 0.5 sqrt(hx^2 + hy^2))."""
    g, mu, r = scene[:, S["g"]], scene[:, S["mu"]], scene[:, S["hz"]]
    sph = c & (scene[:, S["shape"]] == 1)
    box = c & ~sph
    if box.any():
        rel = v[:, :2].copy()
        rel[:, 0] -= u
        speed = np.linalg.norm(rel, axis=1)
        dv = np.minimum(speed, mu * g * dts)
        scale = np.where(speed > 1e-9, dv / np.maximum(speed, 1e-9), 0.0)
        v[box, :2] -= rel[box] * scale[box, None]
        hx, hy = scene[:, S["hx"]], scene[:, S["hy"]]
        d2 = hx * hx + hy * hy
        dw = mu * g * 0.5 * np.sqrt(d2) / (d2 / 3) * dts
        wz = w[:, 2]
        w[box, 2] = (np.sign(wz) * np.maximum(np.abs(wz) - dw, 0.0))[box]
        w[box, :2] = 0.0                                # a box on a surface does not tumble (v1)
    if sph.any():
        slip = np.stack([v[:, 0] - r * w[:, 1] - u, v[:, 1] + r * w[:, 0]], 1)
        s_mag = np.linalg.norm(slip, axis=1)
        dv = np.minimum(s_mag / 3.5, mu * g * dts)
        k = np.where(s_mag > 1e-9, dv / np.maximum(s_mag, 1e-9), 0.0)
        dvx, dvy = -slip[:, 0] * k, -slip[:, 1] * k
        v[sph, 0] += dvx[sph]
        v[sph, 1] += dvy[sph]
        w[sph, 0] += (2.5 / r * dvy)[sph]
        w[sph, 1] += (-2.5 / r * dvx)[sph]
        # rolling (the slip is gone): rolling resistance on the motion relative to the surface
        rolling = sph & (s_mag / 3.5 <= mu * g * dts)
        rel = np.stack([v[:, 0] - u, v[:, 1]], 1)
        rs = np.linalg.norm(rel, axis=1)
        drr = np.minimum(rs, scene[:, S["crr"]] * g * dts)
        kr = np.where(rs > 1e-9, drr / np.maximum(rs, 1e-9), 0.0)
        v[rolling, 0] -= (rel[:, 0] * kr)[rolling]
        v[rolling, 1] -= (rel[:, 1] * kr)[rolling]
        w[rolling, 1] = ((v[:, 0] - u) / r)[rolling]            # still rolling without slip
        w[rolling, 0] = (-v[:, 1] / r)[rolling]


def add_rotation(scene: np.ndarray, p: np.ndarray, v: np.ndarray, seed: int, group: int = 1,
                 min_rail_w: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """World v1: make half the bodies spheres (radius 1.5-4 cm, rolling resistance 0.002-0.05
    log-uniform), give every body a heading and a spin, and put half the belts between guide rails
    (channel half-width min_rail_w-0.35 m, rails 3-8 cm high; one draw per scene of `group` bodies;
    starting positions moved inside the channel). Own generator: the v0 draws are unchanged.
    A sphere resting on the belt is rolling with it; a resting box does not spin."""
    n = len(scene)
    rng = np.random.default_rng(seed + 9000)
    ng = n // group
    has = np.repeat(rng.random(ng) < 0.5, group)
    scene[:, S["rail_w"]] = np.where(has, np.repeat(rng.uniform(min_rail_w, 0.35, ng), group), 0.0)
    scene[:, S["rail_h"]] = np.where(has, np.repeat(rng.uniform(0.03, 0.08, ng), group), 0.0)
    on_belt = np.abs(p[:, 2] - scene[:, S["hz"]]) < 1e-9          # resting launches
    lift = p[:, 2] - scene[:, S["hz"]]                               # drop height above the support
    sph = rng.random(n) < 0.5
    r = rng.uniform(0.015, 0.04, n)
    for k in ("hx", "hy", "hz"):
        scene[sph, S[k]] = r[sph]
    scene[:, S["shape"]] = sph.astype(float)
    scene[sph, S["crr"]] = np.exp(rng.uniform(np.log(0.002), np.log(0.05), sph.sum()))
    p[:, 2] = scene[:, S["hz"]] + lift
    yaw = rng.uniform(-np.pi, np.pi, n)
    rw = scene[:, S["rail_w"]]
    reach = np.maximum(scene[:, S["hx"]], scene[:, S["hy"]]) * np.sqrt(2) + 0.005
    lim = np.maximum(rw - reach, 0.0)
    p[:, 1] = np.where(rw > 0, np.clip(p[:, 1], -lim, lim), p[:, 1])
    w = np.zeros((n, 3))
    w[:, 2] = rng.normal(0.0, 3.0, n)
    w[sph, :2] = rng.normal(0.0, 5.0, (sph.sum(), 2))
    w[on_belt] = 0.0
    return yaw, w


def _kicks(n: int, kick_frac: float, seed: int, frames: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    kick_frame = np.full(n, -1)
    kick_dv = np.zeros((n, 3))
    if kick_frac > 0:
        krng = np.random.default_rng(seed)
        hit = krng.random(n) < kick_frac
        kick_frame[hit] = krng.integers(frames[0], frames[1], hit.sum())
        ang = krng.uniform(0, 2 * np.pi, n)
        mag = krng.uniform(0.5, 2.0, n)
        kick_dv[:, 0], kick_dv[:, 1] = mag * np.cos(ang), mag * np.sin(ang)
        kick_dv[:, 2] = krng.uniform(0.0, 1.0, n)
        kick_dv[~hit] = 0.0
    return kick_frame, kick_dv


def _integrate(p, v, scene, frames, kick_frame, kick_dv, w=None, yaw=None) -> Episodes:
    n = len(p)
    pos = np.empty((n, frames, 3), np.float32)
    contact = np.empty((n, frames), bool)
    yaws = np.empty((n, frames), np.float32) if w is not None else None
    omegas = np.empty((n, frames, 3), np.float32) if w is not None else None
    dts = DT / SUBSTEPS
    for f in range(frames):
        kicked = kick_frame == f
        if kicked.any():
            v[kicked] += kick_dv[kicked]
        c = np.zeros(n, bool)
        for _ in range(SUBSTEPS):
            c |= step(p, v, scene, dts, w, yaw)
        pos[:, f] = p
        # touched a support at any substep of the frame (a mid-frame bounce is contact, not free)
        contact[:, f] = c
        if w is not None:
            yaws[:, f], omegas[:, f] = yaw, w
    return Episodes(pos=pos, contact=contact, scene=scene.astype(np.float32), kick_frame=kick_frame,
                    kick_dv=kick_dv.astype(np.float32), yaw=yaws, omega=omegas)


def simulate(n: int, frames: int = 180, seed: int = 0, kick_frac: float = 0.0,
             kick_frames: tuple[int, int] = (45, 140),
             mu_range: tuple[float, float] = (0.2, 0.8), world: str = "v0") -> Episodes:
    """world: "v0" (the benchmark v0 world: boxes, translation only) or "v1" (rotation: rolling
    spheres and spinning boxes; see add_rotation).
    mu_range: friction range (the benchmark's is 0.2-0.8; with a lower bound below 0.2, half the
    scenes are slippery, log-uniform down to it, as the first real take suggests). The benchmark's
    sets never change it.
    kick_frac > 0: that fraction of trajectories receives one unphysical push (an instantaneous
    velocity change of 0.5-2 m/s, mostly horizontal) at a random frame; the anomaly the surprise
    benchmark must detect. The pushes come from their own generator, so the physics of every
    trajectory up to its push is the same as without them."""
    rng = np.random.default_rng(seed)
    scene = sample_scene(n, rng, mu_range)
    p, v = sample_initial(scene, rng)
    yaw, w = add_rotation(scene, p, v, seed) if world == "v1" else (None, None)
    kick_frame, kick_dv = _kicks(n, kick_frac, seed + 1000, kick_frames)
    return _integrate(p, v, scene, frames, kick_frame, kick_dv, w, yaw)


def simulate_groups(n_groups: int, k: int = 4, frames: int = 180, seed: int = 0,
                    kick_frac: float = 0.0, world: str = "v0") -> Episodes:
    """n_groups scenes with k bodies each (rows g*k .. g*k+k-1): the world (belt, floor, gravity,
    belt speed, restitution, friction) is shared inside a group, sizes, shapes and launches are per
    body. Bodies do not collide with each other; they start in separate lanes across the belt."""
    rng = np.random.default_rng(seed + 5000)
    world_sc = sample_scene(n_groups, rng)
    scene = np.repeat(world_sc, k, axis=0)
    for key in ("hx", "hy", "hz"):
        scene[:, S[key]] = rng.uniform(0.01, 0.04, n_groups * k)
    p, v = sample_initial(scene, rng)
    lanes = (np.arange(k) - (k - 1) / 2) / max(k - 1, 1) * 0.4        # -0.2 .. 0.2 m across the belt
    p[:, 1] = np.tile(lanes, n_groups) + rng.normal(0, 0.01, n_groups * k)
    n = n_groups * k
    yaw, w = (add_rotation(scene, p, v, seed + 5000, group=k, min_rail_w=0.28) if world == "v1"
              else (None, None))
    kick_frame, kick_dv = _kicks(n, kick_frac, seed + 6000, (45, 140))
    return _integrate(p, v, scene, frames, kick_frame, kick_dv, w, yaw)


def splits(n_train: int = 16000, n_val: int = 2000, n_test: int = 2000, frames: int = 180
           ) -> dict[str, Episodes]:
    """Fixed seeds per split: train 0, val 1, test 2."""
    return {"train": simulate(n_train, frames, seed=0),
            "val": simulate(n_val, frames, seed=1),
            "test": simulate(n_test, frames, seed=2)}
