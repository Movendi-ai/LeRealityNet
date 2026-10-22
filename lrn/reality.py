"""A richer world that plays "reality" for experiment E1 (papers/self-training-physical-ai): world v1
plus effects a twin designer does not model, at a chosen complexity.

    python -m lrn.reality --complexity 3 --session 0     # statistics of one session's trajectories

World v1 (lrn.sim) is the twin's world: a careful designer's simulator, with its parameters
randomized. Reality is world v1 in one **installation** (a session: one belt, one floor, one
gravity, one pair of rails, one friction, shared by every trajectory of the session) plus hidden
effects whose parameters are drawn per session:

- complexity 0: nothing more (world v1, one installation);
- complexity 1, the machine: the belt speed surges (a slow oscillation) and stalls (short drops to
  a tenth of its speed); friction patches along the belt (worn or sticky spots that scale the
  friction and the rolling resistance);
- complexity 2, the objects: spheres are out of round, so a rolling one wobbles sideways at its
  rolling frequency and veers with a constant bias;
- complexity 3, people: an operator's hand pushes objects (a horizontal velocity change, mostly
  back against the belt) or holds them still for a moment, at a rate and in a zone that are the
  operator's habit.

A strength multiplier scales every hidden effect continuously (0: none, 1: the reference), for a
smooth sweep between the twin's world and a system the twin knows little about.

Nothing here changes lrn.sim: worlds v0 and v1 stay bit-identical. The trajectories come back as
lrn.sim.Episodes, so every harness reads them; the scene columns hold the installation's nominal
values (the belt's nominal speed, the base friction), which a model never reads, and `extras`
holds what happened (the belt's actual speed, holds and pushes) for diagnostics only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from . import sim
from .sim import DT, SUBSTEPS, Episodes, S

COMPLEXITIES = (0, 1, 2, 3)
INSTALLATION = ("x_end", "z_floor", "g", "vb", "e", "mu", "rail_w", "rail_h")


@dataclass
class Session:
    """One installation and its hidden effects (all drawn from the session's own generator)."""
    scene: dict            # the installation's world v1 columns
    surge_amp: float       # belt speed oscillation, fraction of the nominal speed
    surge_hz: float
    stall_rate: float      # stalls per second
    stall_s: tuple         # stall duration range (s)
    patches: np.ndarray    # (k, 3): x start, x end, friction factor
    wobble: tuple          # out-of-roundness: lateral acceleration amplitude range (m/s^2 per g)
    veer: float            # veer bias spread (m/s^2 per g)
    hand_rate: float       # interventions per second, per object inside the hand's zone
    hand_zone: tuple       # x range the operator reaches
    hold_frac: float       # share of interventions that are holds (the rest are pushes)


def draw_session(session: int, strength: float = 1.0) -> Session:
    """strength scales every hidden effect (0: none, 1: the reference, 2: twice as strong): the belt's
    surge amplitude and stall rate, the patches' departure from the base friction, the wobble and
    veer, and the hand's rate. The draws themselves do not depend on it, so a session is the same
    installation at every strength."""
    rng = np.random.default_rng(20000 + session)
    sc = sim.sample_scene(1, rng)[0]
    inst = {k: float(sc[S[k]]) for k in INSTALLATION}
    inst["vb"] = float(rng.uniform(0.15, 0.6))            # an installation's belt moves
    inst["x_end"] = float(rng.uniform(0.8, 1.5))
    has_rails = rng.random() < 0.7
    inst["rail_w"] = float(rng.uniform(0.08, 0.2)) if has_rails else 0.0
    inst["rail_h"] = float(rng.uniform(0.03, 0.08)) if has_rails else 0.0
    k = int(rng.integers(2, 5))
    starts = np.sort(rng.uniform(-0.8, inst["x_end"] - 0.2, k))
    widths = rng.uniform(0.05, 0.2, k)
    factors = np.where(rng.random(k) < 0.5, rng.uniform(0.15, 0.4, k), rng.uniform(1.6, 2.5, k))
    zone_lo = float(rng.uniform(-0.6, 0.0))
    surge, surge_hz, stall = rng.uniform(0.1, 0.4), rng.uniform(0.2, 1.0), rng.uniform(0.1, 0.5)
    wob_hi, veer = rng.uniform(0.05, 0.12), rng.uniform(0.005, 0.03)
    hand, zone_w, hold = rng.uniform(0.8, 2.0), rng.uniform(0.4, 0.8), rng.uniform(0.2, 0.6)
    k_s = float(strength)
    factors = np.exp(np.log(factors) * k_s)                   # strength 0: factor 1, no patch
    return Session(scene=inst, surge_amp=float(min(surge * k_s, 0.9)), surge_hz=float(surge_hz),
                   stall_rate=float(stall * k_s), stall_s=(0.2, 0.6),
                   patches=np.stack([starts, starts + widths, factors], 1),
                   wobble=(0.02 * k_s, float(wob_hi * k_s)), veer=float(veer * k_s),
                   hand_rate=float(hand * k_s), hand_zone=(zone_lo, zone_lo + float(zone_w)),
                   hold_frac=float(hold))


def simulate(n: int, complexity: int = 0, session: int = 0, seed: int = 0, frames: int = 180,
             strength: float = 1.0) -> Episodes:
    """n trajectories of one session at the given complexity (which effects exist) and strength (how
    strong they are). The objects and their launches come from world v1's generators (seed); the
    installation and the hidden effects from the session."""
    if complexity not in COMPLEXITIES:
        raise ValueError(f"complexity must be one of {COMPLEXITIES}")
    ses = draw_session(session, strength)
    rng = np.random.default_rng(seed)
    scene = sim.sample_scene(n, rng)
    p, v = sim.sample_initial(scene, rng)
    for k, val in ses.scene.items():
        scene[:, S[k]] = val
    p[:, 0] = np.minimum(p[:, 0], ses.scene["x_end"] - 0.05)
    yaw, w = sim.add_rotation(scene, p, v, seed)
    for k in ("rail_w", "rail_h"):                            # the installation's rails, not v1's draw
        scene[:, S[k]] = ses.scene[k]
    rw = scene[:, S["rail_w"]]
    reach = np.maximum(scene[:, S["hx"]], scene[:, S["hy"]]) * np.sqrt(2) + 0.005
    lim = np.maximum(rw - reach, 0.0)
    p[:, 1] = np.where(rw > 0, np.clip(p[:, 1], -lim, lim), p[:, 1])
    resting = (np.abs(p[:, 2] - scene[:, S["hz"]]) < 1e-9) & (v[:, 2] == 0)
    v[resting, 0] = ses.scene["vb"]                           # resting on this installation's belt
    return _integrate(p, v, scene, frames, w, yaw, ses, complexity, np.random.default_rng(seed + 31337))


def belt_speed(ses: Session, n: int, frames: int, rng: np.random.Generator, on: bool) -> np.ndarray:
    """(n, frames) the belt's actual speed: the nominal speed, surging and stalling (complexity >= 1)."""
    vb = np.full((n, frames), ses.scene["vb"])
    if not on:
        return vb
    t = np.arange(frames) * DT
    phase = rng.uniform(0, 2 * np.pi, n)
    vb = vb * (1 + ses.surge_amp * np.sin(2 * np.pi * ses.surge_hz * t[None] + phase[:, None]))
    left = np.zeros(n, int)                                   # frames of stall remaining
    for f in range(frames):
        start = (left == 0) & (rng.random(n) < ses.stall_rate * DT)
        left[start] = (rng.uniform(*ses.stall_s, start.sum()) / DT).astype(int)
        stalled = left > 0
        vb[stalled, f] *= 0.1
        left[stalled] -= 1
    return vb


def friction_factor(ses: Session, x: np.ndarray) -> np.ndarray:
    """The patches' friction factor at positions x (1 elsewhere)."""
    fac = np.ones_like(x)
    for x0, x1, k in ses.patches:
        fac = np.where((x >= x0) & (x < x1), k, fac)
    return fac


def _integrate(p, v, scene, frames, w, yaw, ses: Session, c: int, rng: np.random.Generator) -> Episodes:
    n = len(p)
    pos = np.empty((n, frames, 3), np.float32)
    contact = np.empty((n, frames), bool)
    yaws = np.empty((n, frames), np.float32)
    omegas = np.empty((n, frames, 3), np.float32)
    vb_t = belt_speed(ses, n, frames, rng, c >= 1)
    sph = scene[:, S["shape"]] == 1
    r = scene[:, S["hz"]]
    wob_amp = rng.uniform(*ses.wobble, n) * scene[:, S["g"]] if c >= 2 else np.zeros(n)
    wob_phase = rng.uniform(0, 2 * np.pi, n)
    veer = rng.normal(0, ses.veer, n) * scene[:, S["g"]] if c >= 2 else np.zeros(n)
    rolled = np.zeros(n)
    held_until = np.full(n, -1)
    held_at = np.zeros((n, 2))
    held = np.zeros((n, frames), bool)
    pushes = np.zeros((n, frames, 3), np.float32)
    base_mu, base_crr = scene[:, S["mu"]].copy(), scene[:, S["crr"]].copy()
    sc = scene.copy()
    dts = DT / SUBSTEPS
    was_contact = np.zeros(n, bool)
    for f in range(frames):
        sc[:, S["vb"]] = vb_t[:, f]
        if c >= 3:                                            # the operator's hand
            on_belt = was_contact & (p[:, 0] < sc[:, S["x_end"]])
            reach = on_belt & (p[:, 0] >= ses.hand_zone[0]) & (p[:, 0] < ses.hand_zone[1]) & (held_until < f)
            act = reach & (rng.random(n) < ses.hand_rate * DT)
            hold = act & (rng.random(n) < ses.hold_frac)
            push = act & ~hold
            held_until[hold] = f + (rng.uniform(0.2, 0.8, hold.sum()) / DT).astype(int)
            held_at[hold] = p[hold, :2]
            if push.any():
                ang = np.pi + rng.normal(0, 0.6, push.sum())       # mostly back, against the belt
                mag = rng.uniform(0.2, 0.8, push.sum())
                dv = np.stack([mag * np.cos(ang), mag * np.sin(ang), np.zeros_like(mag)], 1)
                v[push] += dv
                pushes[push, f] = dv
        hold_now = held_until >= f
        cf = np.zeros(n, bool)
        for _ in range(SUBSTEPS):
            if c >= 1:
                fac = friction_factor(ses, p[:, 0])
                on = p[:, 0] < sc[:, S["x_end"]]
                sc[:, S["mu"]] = np.minimum(base_mu * np.where(on, fac, 1.0), 1.5)
                sc[:, S["crr"]] = base_crr * np.where(on, fac, 1.0)
            cs = sim.step(p, v, sc, dts, w, yaw)
            cf |= cs
            if c >= 2:                                        # out-of-round spheres wobble and veer
                roll = sph & cs
                u = np.where(p[:, 0] < sc[:, S["x_end"]], sc[:, S["vb"]], 0.0)   # the surface's speed
                slide = np.hypot(v[:, 0] - u, v[:, 1])
                rolled[roll] += slide[roll] * dts                   # distance rolled on the surface
                a_y = wob_amp * np.sin(rolled / r + wob_phase) + veer
                v[roll, 1] += a_y[roll] * dts
            if hold_now.any():                                # held still in the hand
                v[hold_now, :2] = 0.0
                p[hold_now, :2] = held_at[hold_now]
                if w is not None:
                    w[hold_now] = 0.0
        was_contact = cf
        pos[:, f], contact[:, f] = p, cf
        yaws[:, f], omegas[:, f] = yaw, w
        held[:, f] = hold_now
    ep = Episodes(pos=pos, contact=contact, scene=scene.astype(np.float32), kick_frame=np.full(n, -1),
                  kick_dv=np.zeros((n, 3), np.float32), yaw=yaws, omega=omegas)
    ep.extras = {"belt_speed": vb_t.astype(np.float32), "held": held, "pushes": pushes,
                 "complexity": c, "session": ses, "contact": contact}
    return ep


def describe(ep: Episodes) -> dict:
    """What the hidden effects did to a set of trajectories (for checks and the paper's figures)."""
    x = ep.extras
    vb = x["belt_speed"]
    lat = np.abs(np.diff(ep.pos[:, :, 1], axis=1)).sum(1)
    return {"complexity": x["complexity"], "trajectories": len(ep.pos),
            "belt_speed_cv": float(vb.std(1).mean() / max(vb.mean(), 1e-9)),
            "stalled_frac": float((vb < 0.2 * x["session"].scene["vb"]).mean()),
            "held_frac": float(x["held"].mean()),
            "pushes_per_traj": float((np.abs(x["pushes"]).sum(-1) > 0).sum(1).mean()),
            "lateral_path_m": float(np.median(lat))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexity", type=int, default=3, choices=COMPLEXITIES)
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()
    ses = draw_session(a.session, a.strength)
    print(f"session {a.session}: {ses.scene}")
    for c in range(a.complexity + 1):
        print(f"complexity {c}: {describe(simulate(a.n, c, a.session, strength=a.strength))}")


if __name__ == "__main__":
    main()
