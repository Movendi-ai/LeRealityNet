"""The miniature world: boxes falling, bouncing and riding a belt that ends in a drop to the floor.

Translation only (no rotation yet), one body per trajectory, bodies never touch each other. The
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

# columns of the per-trajectory scene array
# skew: the belt's direction of travel, rad from +x (0 in the benchmark)
SCENE_COLS = ("x_end", "z_floor", "hx", "hy", "hz", "g", "vb", "e", "mu", "skew")
S = {name: i for i, name in enumerate(SCENE_COLS)}

REST_VZ = 0.15  # m/s: a bounce slower than this is absorbed (the body settles)


@dataclass
class Episodes:
    pos: np.ndarray      # (N, F, 3) float32, truth centre, m
    contact: np.ndarray  # (N, F) bool, touched a support during the frame (f-1, f]
    scene: np.ndarray    # (N, len(SCENE_COLS)) float32
    kick_frame: np.ndarray | None = None  # (N,) int, frame of an unphysical push (-1: none)
    kick_dv: np.ndarray | None = None     # (N, 3) float32, the push (m/s)

    def __len__(self) -> int:
        return len(self.pos)


def support_z(x: np.ndarray, scene: np.ndarray) -> np.ndarray:
    return np.where(x < scene[:, S["x_end"]], 0.0, scene[:, S["z_floor"]])


def sample_scene(n: int, rng: np.random.Generator, mu_range: tuple[float, float] = (0.2, 0.8),
                 skew_deg: float = 0.0) -> np.ndarray:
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
    if skew_deg > 0:      # half the belts carry at an angle to x (misaligned tracking; own generator)
        krng = np.random.default_rng(8888)
        sk = krng.random(n) < 0.5
        sc[sk, S["skew"]] = np.radians(krng.uniform(-skew_deg, skew_deg, sk.sum()))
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
    sk = scene[:, S["skew"]]
    v[rest, 0] = vb[rest] * np.cos(sk[rest])
    v[rest, 1] = vb[rest] * np.sin(sk[rest])
    v[throw, 0] = rng.normal(0.0, 2.0, throw.sum())
    v[throw, 1] = rng.normal(0.0, 0.3, throw.sum())
    v[throw, 2] = rng.uniform(0.5, 4.0, throw.sum())
    return p, v


def step(p: np.ndarray, v: np.ndarray, scene: np.ndarray, dts: float) -> np.ndarray:
    """One substep in place; returns the contact flag."""
    g, hz, e, mu = (scene[:, S[k]] for k in ("g", "hz", "e", "mu"))
    x_end, vb = scene[:, S["x_end"]], scene[:, S["vb"]]

    # the belt block is a wall for a body that was ALREADY below the belt top (on the floor side);
    # tested on the pre-move height, so a body landing on the belt is never mistaken for one
    below_top = (p[:, 2] - hz) < -1e-3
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
        sk = scene[:, S["skew"]]
        rel = v[:, :2].copy()
        rel[:, 0] -= u * np.cos(sk)
        rel[:, 1] -= u * np.sin(sk)
        speed = np.linalg.norm(rel, axis=1)
        dv = np.minimum(speed, mu * g * dts)
        scale = np.where(speed > 1e-9, dv / np.maximum(speed, 1e-9), 0.0)
        v[c, :2] -= rel[c] * scale[c, None]
    return contact


def simulate(n: int, frames: int = 180, seed: int = 0, kick_frac: float = 0.0,
             kick_frames: tuple[int, int] = (45, 140),
             mu_range: tuple[float, float] = (0.2, 0.8),
             skew_deg: float = 0.0) -> Episodes:
    """mu_range: friction range (the benchmark's is 0.2-0.8; with a lower bound below 0.2, half the
    scenes are slippery, log-uniform down to it, as the first real take suggests). The benchmark's
    sets never change it.
    kick_frac > 0: that fraction of trajectories receives one unphysical push (an instantaneous
    velocity change of 0.5-2 m/s, mostly horizontal) at a random frame; the anomaly the surprise
    benchmark must detect. The pushes come from their own generator, so the physics of every
    trajectory up to its push is the same as without them."""
    rng = np.random.default_rng(seed)
    scene = sample_scene(n, rng, mu_range, skew_deg)
    p, v = sample_initial(scene, rng)
    kick_frame = np.full(n, -1)
    kick_dv = np.zeros((n, 3))
    if kick_frac > 0:
        krng = np.random.default_rng(seed + 1000)
        hit = krng.random(n) < kick_frac
        kick_frame[hit] = krng.integers(kick_frames[0], kick_frames[1], hit.sum())
        ang = krng.uniform(0, 2 * np.pi, n)
        mag = krng.uniform(0.5, 2.0, n)
        kick_dv[:, 0], kick_dv[:, 1] = mag * np.cos(ang), mag * np.sin(ang)
        kick_dv[:, 2] = krng.uniform(0.0, 1.0, n)
        kick_dv[~hit] = 0.0
    pos = np.empty((n, frames, 3), np.float32)
    contact = np.empty((n, frames), bool)
    dts = DT / SUBSTEPS
    for f in range(frames):
        kicked = kick_frame == f
        if kicked.any():
            v[kicked] += kick_dv[kicked]
        c = np.zeros(n, bool)
        for _ in range(SUBSTEPS):
            c |= step(p, v, scene, dts)
        pos[:, f] = p
        # touched a support at any substep of the frame (a mid-frame bounce is contact, not free)
        contact[:, f] = c
    return Episodes(pos=pos, contact=contact, scene=scene.astype(np.float32),
                    kick_frame=kick_frame, kick_dv=kick_dv.astype(np.float32))


def simulate_groups(n_groups: int, k: int = 4, frames: int = 180, seed: int = 0,
                    kick_frac: float = 0.0) -> Episodes:
    """n_groups scenes with k bodies each (rows g*k .. g*k+k-1): the world (belt, floor, gravity,
    belt speed, restitution, friction) is shared inside a group, sizes and launches are per body.
    Bodies do not collide with each other (v0 limit); they start in separate lanes across the belt."""
    rng = np.random.default_rng(seed + 5000)
    world = sample_scene(n_groups, rng)
    scene = np.repeat(world, k, axis=0)
    for key in ("hx", "hy", "hz"):
        scene[:, S[key]] = rng.uniform(0.01, 0.04, n_groups * k)
    p, v = sample_initial(scene, rng)
    lanes = (np.arange(k) - (k - 1) / 2) / max(k - 1, 1) * 0.4        # -0.2 .. 0.2 m across the belt
    p[:, 1] = np.tile(lanes, n_groups) + rng.normal(0, 0.01, n_groups * k)
    n = n_groups * k
    kick_frame = np.full(n, -1)
    kick_dv = np.zeros((n, 3))
    if kick_frac > 0:                      # unexpected interventions, as in simulate(kick_frac=...)
        krng = np.random.default_rng(seed + 6000)
        hit = krng.random(n) < kick_frac
        kick_frame[hit] = krng.integers(45, 140, hit.sum())
        ang, mag = krng.uniform(0, 2 * np.pi, n), krng.uniform(0.5, 2.0, n)
        kick_dv[:, 0], kick_dv[:, 1] = mag * np.cos(ang), mag * np.sin(ang)
        kick_dv[:, 2] = krng.uniform(0.0, 1.0, n)
        kick_dv[~hit] = 0.0
    pos = np.empty((n, frames, 3), np.float32)
    contact = np.empty((n, frames), bool)
    dts = DT / SUBSTEPS
    for f in range(frames):
        kicked = kick_frame == f
        if kicked.any():
            v[kicked] += kick_dv[kicked]
        c = np.zeros(n, bool)
        for _ in range(SUBSTEPS):
            c |= step(p, v, scene, dts)
        pos[:, f] = p
        contact[:, f] = c
    return Episodes(pos=pos, contact=contact, scene=scene.astype(np.float32),
                    kick_frame=kick_frame, kick_dv=kick_dv.astype(np.float32))


def splits(n_train: int = 16000, n_val: int = 2000, n_test: int = 2000, frames: int = 180
           ) -> dict[str, Episodes]:
    """Fixed seeds per split: train 0, val 1, test 2."""
    return {"train": simulate(n_train, frames, seed=0),
            "val": simulate(n_val, frames, seed=1),
            "test": simulate(n_test, frames, seed=2)}
