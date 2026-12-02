"""The reality-model loop: predict, observe, compare, correct; persist when unobserved.

Per body the model keeps a state (position, velocity, their covariance) and the history of what it
believes the body did. Every frame:

    predict   the process model gives the acceleration a and its sigma; x' = F x + B a, P' = F P F' + Q
    observe   an observation arrives, or not (occlusion)
    compare   innovation y = z - p', its covariance S = P'_pp + R, surprise NIS = y' S^-1 y
    correct   Kalman update with z; the history takes z
    persist   no observation: the prediction stands as the state, and the history takes the prediction

The process model is pluggable (constant velocity, ballistic, or the learned network), and every
one gets the same filter and one tuned noise scale, so the comparison is about the dynamics only.
Axes are independent (diagonal Q and R), so the covariance is kept as three 2 x 2 blocks.

Benchmarks (`python -m lrn.loop` -> out/results/; with --publish -> results/loop.json, docs/results_loop.md):

- persistence: hide the body for K frames; when it reappears, the error of the prediction and
  whether the true observation falls inside the 99 % gate;
- identity: at reappearance a look-alike appears 2-20 cm from the body; the model keeps the
  identity if the true observation is the more likely of the two AND inside the gate
  (the correspondence problem in its smallest form);
- surprise: some trajectories receive an unphysical push; the push frames' NIS should stand out
  from ordinary frames and, above all, from landings and bounces, which are physics;
- filtering: with every frame observed, the error of the corrected state against the truth.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import math

import torch

from . import sim
from .data import REGIMES, EpisodeSet
from .model import OUT, load, model_paths, output_paths
from .predict import SIGMA_OBS, Ballistic, ConstantVelocity, QuadraticFit, T, ls_velocity, support_z
from .sim import DT, REST_VZ, S

CONTACT_SIGMA_E = 0.1             # E5: the uncertainty of a contact's restitution
GATE_99 = 11.345                  # chi-square, 3 dof, 99 %
GAPS = (6, 15, 30, 60)            # frames hidden: 0.1, 0.25, 0.5, 1.0 s
DISTRACTOR_CM = (2.0, 20.0)       # log-uniform distance of the look-alike
ROOT = OUT.parent


class Tracker:
    """A batch of independent Kalman filters, one body each, with a pluggable process model."""

    def __init__(self, pred, hist: torch.Tensor, scene: torch.Tensor, q_scale: float = 1.0,
                 sigma_a: float = 1.0, act_hist: torch.Tensor | None = None, model_noise: bool = True,
                 r_support: torch.Tensor | None = None, orient: torch.Tensor | None = None):
        """model_noise False: the filter's process noise is the fixed sigma_a * q_scale, whatever sigma
        the model forecasts (the model still gives the mean acceleration).
        orient (E8): the observed orientation feature over the history (B, T, 3), or one (B, 3) for
        all of it; the filter keeps the latest (self.orient), takes a new one with each seen
        observation (correct's `o`) and holds it through a forecast. Only a model that reads it
        (reads_orient) gets it."""
        self.pred, self.scene = pred, scene
        self.q_scale, self.sigma_a, self.model_noise = q_scale, sigma_a, model_noise
        self.r_support = r_support         # E6: see contact()
        o_hist = orient if orient is not None and orient.dim() == 3 else None
        self.orient = orient[:, 0].clone() if o_hist is not None else orient
        self.hist = hist.clone()
        self.p = hist[:, -1].clone()
        self.v = ls_velocity(hist)
        n = len(hist)
        dev = hist.device
        self.P00 = torch.full((n, 3), SIGMA_OBS ** 2, device=dev)
        self.P01 = torch.zeros(n, 3, device=dev)
        self.P11 = torch.full((n, 3), 0.1 ** 2, device=dev)   # the least-squares start: ~0.1 m/s
        self.recurrent = getattr(pred, "recurrent", False)
        if self.recurrent:
            # a latent model builds its state by running the loop over the observed history
            self.h = pred.init_latent(n, dev)
            self.p, self.v = hist[:, 0].clone(), torch.zeros(n, 3, device=dev)
            self.P11 = torch.ones(n, 3, device=dev)
            seen = torch.ones(n, dtype=torch.bool, device=dev)
            for k in range(1, hist.shape[1]):
                self.predict(None if act_hist is None else act_hist[:, k])
                self.correct(hist[:, k], seen, o=None if o_hist is None else o_hist[:, k])
            self.hist = hist.clone()

    def reset(self, rows: torch.Tensor, p: torch.Tensor, R: torch.Tensor) -> None:
        """Start new tracks in `rows` (a track birth): position p (B, 3) with variance R, velocity
        unknown (zero, 1 m/s std), fresh memory, a history that holds p."""
        self.p[rows], self.v[rows] = p, 0.0
        self.P00[rows], self.P01[rows], self.P11[rows] = R, 0.0, 1.0
        self.hist[rows] = p[:, None].expand(-1, self.hist.shape[1], -1)
        if self.recurrent:
            self.h[rows] = self.pred.init_latent(len(rows), self.h.device)

    def predict(self, action: torch.Tensor | None = None) -> None:
        """action: (B, 3) commanded velocity impulse for this frame. A model that reads actions gets
        it as an input; for any other model the filter applies it to its own velocity (known physics:
        an impulse changes the velocity by exactly dv)."""
        if action is not None and not getattr(self.pred, "uses_actions", False):
            self.v = self.v + action
            action = None
        if self.recurrent and getattr(self.pred, "uses_actions", False):
            if action is None:
                action = torch.zeros_like(self.v)
            self.last_action = action
            a, sa = self.pred.accel_latent(self.h, self.p, self.v, self.scene, action, **self._orient())
        elif self.recurrent:
            a, sa = self.pred.accel_latent(self.h, self.p, self.v, self.scene, **self._orient())
        else:
            a, sa = self.pred.accel(self.hist, self.v, self.scene)
        if sa is None or not self.model_noise:
            sa = torch.full_like(a, self.sigma_a)
        q = (sa * self.q_scale) ** 2
        y_before = self.p[:, 1]
        self.p = self.p + self.v * DT + 0.5 * a * DT * DT
        self.v = self.v + a * DT
        P00 = self.P00 + 2 * DT * self.P01 + DT * DT * self.P11 + q * DT ** 4 / 4
        P01 = self.P01 + DT * self.P11 + q * DT ** 3 / 2
        P11 = self.P11 + q * DT * DT
        self.P00, self.P01, self.P11 = P00, P01, P11
        if getattr(self.pred, "contacts", False):
            self.contact(y_before)

    def contact(self, y_before: torch.Tensor) -> None:
        """E5, the hybrid process model: the singular forces applied explicitly, as the simulator
        does. A body whose predicted side crosses a guide rail (its centre inside the channel before
        the step, its bottom below the rails' top, moving toward the rail) or whose bottom goes
        below the support while falling is reflected: the penetration mirrored and the normal
        velocity reversed, both scaled by the restitution (lrn.latent.LatentNet.contact_params). On the
        reflected axis the velocity's covariance follows the map (P01 by -e, P11 by e^2) and gains
        the impulse's own uncertainty, (CONTACT_SIGMA_E * the speed into the contact)^2. The rails'
        face and the support sit where the installation's offsets put them (identified on the system;
        zero in simulation)."""
        sc = self.scene
        e_rail, e_belt, d_rail, d_sup = self.pred.contact_params(sc)
        r, rh = sc[:, S["hz"]], sc[:, S["rail_h"]]
        rw = torch.where(sc[:, S["rail_w"]] > 0, sc[:, S["rail_w"]] + d_rail, sc[:, S["rail_w"]])
        p, v = self.p, self.v
        inside = (p[:, 0] < sc[:, S["x_end"]])
        live = (rw > 0) & inside & (p[:, 2] - r - d_sup < rh) & (y_before.abs() < rw)
        y, vy = p[:, 1], v[:, 1]
        hit_y = torch.zeros_like(live)
        for sgn in (1.0, -1.0):
            h = live & (sgn * p[:, 1] + r > rw) & (sgn * v[:, 1] > 0)
            depth = sgn * p[:, 1] + r - rw
            y = torch.where(h, sgn * (rw - r - e_rail * depth), y)
            vy = torch.where(h, -e_rail * v[:, 1], vy)
            hit_y = hit_y | h
        s = support_z(p[:, 0], sc) + d_sup
        # E6: how far the body reaches below its centre; its half-height unless the harness gives the
        # lowest point from an observed orientation (r_support, (B,), held through a forecast)
        r_sup = self.r_support if getattr(self, "r_support", None) is not None else r
        depth = s + r_sup - p[:, 2]
        hit_z = (depth > 0) & (v[:, 2] < 0)
        z = torch.where(hit_z, s + r_sup + e_belt * depth, p[:, 2])
        vz = torch.where(hit_z, -e_belt * v[:, 2], v[:, 2])
        if getattr(self.pred, "contact_rest", False):
            # E5b, the simulator's support exactly: a body in contact is put on the surface, a bounce
            # slower than REST_VZ is absorbed (it rests); only a real bounce counts as an impulse
            touch = depth > 0
            z = torch.where(touch, s + r_sup, p[:, 2])
            vz = torch.where(touch & (vz < REST_VZ), torch.zeros_like(vz), vz)
            hit_z = hit_z & (vz > 0)
        one = torch.ones_like(e_rail)
        hit = torch.stack([torch.zeros_like(live), hit_y, hit_z], 1)
        e_axis = torch.stack([one, torch.where(hit_y, e_rail, one), torch.where(hit_z, e_belt, one)], 1)
        v_in = torch.where(hit, v.abs(), torch.zeros_like(v))
        self.p = torch.stack([p[:, 0], y, z], 1)
        self.v = torch.stack([v[:, 0], vy, vz], 1)
        self.P01 = torch.where(hit, -e_axis * self.P01, self.P01)
        self.P11 = torch.where(hit, e_axis ** 2 * self.P11 + (CONTACT_SIGMA_E * v_in) ** 2, self.P11)

    def nis(self, z: torch.Tensor, R: torch.Tensor | None = None) -> torch.Tensor:
        y = z - self.p
        return (y * y / (self.P00 + (SIGMA_OBS ** 2 if R is None else R))).sum(-1)

    def _orient(self) -> dict:
        return {"orient": self.orient} if getattr(self.pred, "reads_orient", False) else {}

    def correct(self, z: torch.Tensor, seen: torch.Tensor, R: torch.Tensor | None = None,
                o: torch.Tensor | None = None) -> None:
        """R: (B, 3) per-observation measurement variance (default: the sensor's SIGMA_OBS^2).
        o: (B, 3) the orientation feature observed with z (E8), taken where seen."""
        if o is not None:
            old = getattr(self, "orient", None)
            self.orient = o if old is None else torch.where(seen[:, None], o, old)
        S = self.P00 + (SIGMA_OBS ** 2 if R is None else R)
        k0, k1 = self.P00 / S, self.P01 / S
        y = z - self.p
        m = seen[:, None]
        self.p = torch.where(m, self.p + k0 * y, self.p)
        self.v = torch.where(m, self.v + k1 * y, self.v)
        P00, P01, P11 = (1 - k0) * self.P00, (1 - k0) * self.P01, self.P11 - k1 * self.P01
        self.P00 = torch.where(m, P00, self.P00)
        self.P01 = torch.where(m, P01, self.P01)
        self.P11 = torch.where(m, P11, self.P11)
        if self.recurrent and getattr(self.pred, "uses_actions", False):
            self.h = self.pred.update_latent(self.h, y / S.sqrt(), seen, self.p, self.v, self.scene,
                                             getattr(self, "last_action", torch.zeros_like(self.v)),
                                             **self._orient())
        elif self.recurrent:
            self.h = self.pred.update_latent(self.h, y / S.sqrt(), seen, self.p, self.v, self.scene,
                                             **self._orient())
        self.hist = torch.cat([self.hist[:, 1:], torch.where(m, z, self.p)[:, None]], dim=1)


SEG = 60          # frames of a training segment scored in the loop
WARMUP = 10       # observed frames the filter settles on first (not scored)
MAX_GAP = 45      # longest training occlusion (0.75 s)


def loop_nll(net, es: EpisodeSet, traj: torch.Tensor, t0: torch.Tensor, gen: torch.Generator,
             actions: bool = False, seg: int = SEG) -> torch.Tensor:
    """Train the process model inside the loop it will run in: the same Kalman filter, differentiable,
    over SEG frames with random occlusion gaps; at every frame the true position is scored under the
    filter's predicted distribution N(p', P'_pp), then the filter corrects if the frame is seen.
    seg: the frames scored (SEG; longer segments reward a memory that keeps hidden physics longer).
    Only a sequence of consistent per-frame accelerations, and a Q the filter can use, scores well."""
    b0 = es.batch(traj, t0, 1)
    hist = b0.hist
    ori = getattr(net, "reads_orient", False) and getattr(es, "orient", None) is not None

    def o_at(f):                                               # E8: the orientation feature observed
        return es.orient[traj, f] if ori else None
    trk = Tracker(net, hist, es.scene[traj], act_hist=b0.act_hist if actions else None,
                  orient=b0.orient_hist if ori else None)

    def act(f):
        return es.action_at(traj, f) if actions else None
    settle = contextlib.nullcontext() if getattr(net, "recurrent", False) else torch.no_grad()
    with settle:                                               # settle on observed frames
        for k in range(1, WARMUP + 1):
            trk.predict(act(t0 + k))
            trk.correct(es.obs_at(traj, t0 + k), torch.ones(len(traj), dtype=torch.bool, device=hist.device),
                        None if getattr(es, "R", None) is None else torch.full_like(hist[:, 0], es.R),
                        o=o_at(t0 + k))
    b = len(traj)
    seen = torch.ones(b, seg, dtype=torch.bool)
    ks = torch.arange(seg)[None]
    for _ in range(2):                                        # up to two gaps per segment
        has = torch.rand(b, generator=gen) < 0.6
        start = torch.randint(0, seg, (b,), generator=gen)
        length = torch.randint(1, MAX_GAP + 1, (b,), generator=gen)
        seen &= ~(has[:, None] & (ks >= start[:, None]) & (ks < (start + length)[:, None]))
    if getattr(es, "every", 1) > 1:                            # a slower camera: every other frame
        seen &= (ks + t0[:, None].cpu() + WARMUP + 1) % es.every == 0
    seen = seen.to(hist.device)
    R = None if getattr(es, "R", None) is None else torch.full_like(hist[:, 0], es.R)
    loss = 0.0
    for k in range(seg):
        f = t0 + WARMUP + 1 + k
        trk.predict(act(f))
        var = trk.P00 + 1e-8
        e = es.pos[traj, f] - trk.p
        loss = loss + (e * e / (2 * var) + 0.5 * torch.log(var)).mean()
        trk.correct(es.obs_at(traj, f), seen[:, k], R, o=o_at(f))
    return loss / seg


def run(pred, es: EpisodeSet, seen: torch.Tensor, q_scale: float, sigma_a: float, stop: int | None = None,
        actions: bool = False) -> dict[str, torch.Tensor]:
    """Run the loop over every trajectory from frame T-1 (a full history observed) to the end.
    seen: (N, F) bool. -> per frame: prior mean, prior position variance, NIS, posterior mean."""
    n, frames = es.n, stop or es.frames
    allt = torch.arange(n)
    ah = es.action_at(allt[:, None], torch.arange(T)[None].expand(n, -1)) if actions else None
    trk = Tracker(pred, es.obs[:, :T], es.scene, q_scale, sigma_a, act_hist=ah)
    prior = torch.zeros(n, frames, 3)
    pvar = torch.zeros(n, frames, 3)
    nis = torch.zeros(n, frames)
    post = torch.zeros(n, frames, 3)
    with torch.no_grad():
        for f in range(T, frames):
            trk.predict(es.action_at(allt, torch.full_like(allt, f)) if actions else None)
            prior[:, f], pvar[:, f] = trk.p, trk.P00
            z = es.obs[:, f]
            nis[:, f] = trk.nis(z)
            trk.correct(z, seen[:, f])
            post[:, f] = trk.p
    return {"prior": prior, "pvar": pvar, "nis": nis, "post": post}


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """P(score of a random positive > score of a random negative), ties counted half."""
    scores = torch.cat([pos, neg])
    order = scores.argsort()
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    # average ranks over ties
    uniq, inv = scores.unique(return_inverse=True)
    sums = torch.zeros(len(uniq)).index_add_(0, inv, ranks)
    cnt = torch.zeros(len(uniq)).index_add_(0, inv, torch.ones_like(ranks))
    ranks = (sums / cnt)[inv]
    r_pos = ranks[:len(pos)].sum()
    return ((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


# --- benchmarks ----------------------------------------------------------------------------------

def persistence(pred, es: EpisodeSet, K: int, q_scale: float, sigma_a: float, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed * 1000 + K)
    lo, hi = T + 8, es.frames - K - 2
    g0 = torch.randint(lo, hi + 1, (es.n,), generator=gen)            # last frame seen before the gap
    r = g0 + K + 1                                                      # reappearance frame
    f = torch.arange(es.frames)[None]
    seen = ~((f > g0[:, None]) & (f < r[:, None]))
    out = run(pred, es, seen, q_scale, sigma_a, stop=int(r.max()) + 1)
    i = torch.arange(es.n)
    err = (out["prior"][i, r] - es.pos[i, r]).norm(dim=-1)
    var = out["pvar"][i, r] + SIGMA_OBS ** 2
    z = es.obs[i, r]
    nis_true = ((z - out["prior"][i, r]) ** 2 / var).sum(-1)
    # the look-alike: a horizontal offset from the true observation
    d = torch.exp(torch.empty(es.n).uniform_(math.log(DISTRACTOR_CM[0]), math.log(DISTRACTOR_CM[1]),
                                             generator=gen)) / 100
    ang = torch.empty(es.n).uniform_(0, 2 * math.pi, generator=gen)
    zd = z + torch.stack([d * torch.cos(ang), d * torch.sin(ang), torch.zeros_like(d)], -1)
    nis_d = ((zd - out["prior"][i, r]) ** 2 / var).sum(-1)
    reacq = nis_true < GATE_99
    ident = reacq & (nis_true < nis_d)
    regime = es.regime(i, g0, K + 1)
    rows = {}
    for name in ("all", "moving") + REGIMES:
        if name == "all":
            m = torch.ones(es.n, dtype=torch.bool)
        elif name == "moving":
            m = regime != REGIMES.index("rest")
        else:
            m = regime == REGIMES.index(name)
        if m.sum() == 0:
            continue
        rows[name] = {"n": int(m.sum()), "err_p50_mm": err[m].median().item() * 1e3,
                      "err_p90_mm": err[m].quantile(0.9).item() * 1e3,
                      "reacquired": reacq[m].float().mean().item(),
                      "identity": ident[m].float().mean().item()}
    return rows


def surprise(pred, es_k: EpisodeSet, kick_frame: torch.Tensor, q_scale: float, sigma_a: float,
             seed: int = 0) -> dict:
    seen = torch.ones(es_k.n, es_k.frames, dtype=torch.bool)
    out = run(pred, es_k, seen, q_scale, sigma_a)
    nis = out["nis"]
    win = 3                                                   # score = max NIS over 3 frames
    score = torch.stack([nis[:, k:k + win].amax(1) if k + win <= es_k.frames else nis[:, k:].amax(1)
                         for k in range(es_k.frames)], 1)
    kicked = kick_frame >= 0
    i = torch.arange(es_k.n)
    pos = score[i[kicked], kick_frame[kicked]]
    calm = ~kicked
    gen = torch.Generator().manual_seed(seed)
    t_rand = torch.randint(45, 140, (es_k.n,), generator=gen)
    neg_all = score[i[calm], t_rand[calm]]
    # physics events: the first landing (contact onset) of each calm trajectory inside the window
    c = es_k.contact
    onset = c[:, 1:] & ~c[:, :-1]
    onset[:, :44] = False
    onset[:, 139:] = False
    has = onset.any(1) & calm
    t_land = onset.float().argmax(1) + 1
    neg_land = score[i[has], t_land[has]]
    thr = neg_all.quantile(0.95)                               # 5 % false alarms on ordinary frames
    thr_d = pos.quantile(0.05)                                 # catches 95 % of the pushes
    return {"landing_alarms_at_95pct_detect": (neg_land >= thr_d).float().mean().item(),
            "ordinary_alarms_at_95pct_detect": (neg_all >= thr_d).float().mean().item(),
            "n_push": int(kicked.sum()), "n_calm": int(calm.sum()), "n_landing": int(has.sum()),
            "auroc_vs_ordinary": auroc(pos, neg_all), "auroc_vs_landings": auroc(pos, neg_land),
            "detect_at_5pct_fa": (pos > thr).float().mean().item(),
            "landing_alarms_at_5pct_fa": (neg_land > thr).float().mean().item()}


def filtering(pred, es: EpisodeSet, q_scale: float, sigma_a: float) -> dict:
    seen = torch.ones(es.n, es.frames, dtype=torch.bool)
    out = run(pred, es, seen, q_scale, sigma_a)
    e_post = (out["post"][:, T:] - es.pos[:, T:]).norm(dim=-1)
    e_obs = (es.obs[:, T:] - es.pos[:, T:]).norm(dim=-1)
    return {"post_p50_mm": e_post.median().item() * 1e3, "post_p90_mm": e_post.quantile(0.9).item() * 1e3,
            "obs_p50_mm": e_obs.median().item() * 1e3}


def tune(pred, es_val: EpisodeSet, grid, key: str) -> tuple[float, dict]:
    """The one tuned scalar per process model: mean identity over the gaps, on the validation set."""
    scores = {}
    for g in grid:
        kw = {"q_scale": g, "sigma_a": 1.0} if key == "q_scale" else {"q_scale": 1.0, "sigma_a": g}
        scores[g] = sum(persistence(pred, es_val, K, **kw)["all"]["identity"] for K in GAPS) / len(GAPS)
    # ties within 0.001 (about 2 events in 4,000) go to the smallest scale: the least noise inflation
    top = max(scores.values())
    best = min(g for g in grid if scores[g] >= top - 1e-3)
    return best, scores


def results_md(rep: dict) -> str:
    world = rep.get("world", "v0")
    name = "loop" if world == "v0" else f"loop_{world}"
    L = [f"# LeRealityNet loop results{'' if world == 'v0' else f' (world {world})'}", "",
         f"Generated by `python -m lrn.loop{'' if world == 'v0' else f' --world {world}'}` ({rep['date']}); "
         f"every number is from `results/{name}.json`. "
         f"Test: {rep['n_test']} trajectories (sim seed 2, observation noise seed 202); surprise test: "
         f"{rep['n_test']} trajectories (sim seed 4, half pushed). Each process model runs in the same "
         "Kalman filter with one noise scale tuned on the validation set (sim seed 1) for mean "
         "identity over the gaps.", "",
         "| process model | tuned | value |", "|---|---|---|"]
    for m in rep["models"]:
        L.append(f"| {m['name']} | {m['tuned_key']} | {m['tuned']:g} |")
    L += ["", "## Persistence and identity through occlusion", "",
          "Hidden for K frames; at reappearance: prediction error p50 / p90 (mm), reacquired (true "
          "observation inside the 99 % gate), identity kept (reacquired and more likely than a "
          "look-alike 2-20 cm away).", ""]
    for scope in ("all", "moving"):
        L += [f"### {scope} ({'every gap' if scope == 'all' else 'gaps where the body is not at rest'})", "",
              "| process model | " + " | ".join(f"K = {K} ({K / sim.FPS:.2f} s)" for K in GAPS) + " |",
              "|---|" + "---|" * len(GAPS)]
        for m in rep["models"]:
            cells = []
            for K in GAPS:
                r = m["persistence"][str(K)][scope]
                cells.append(f"{r['err_p50_mm']:.1f} / {r['err_p90_mm']:.0f} mm, "
                             f"R {r['reacquired']:.2f}, ID {r['identity']:.2f}")
            L.append(f"| {m['name']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### identity by regime of the gap, K = 30 (0.5 s)", ""]
    regs = [r for r in REGIMES if r in rep["models"][0]["persistence"]["30"]]
    L += ["| process model | " + " | ".join(f"{r} (n={rep['models'][0]['persistence']['30'][r]['n']})"
                                            for r in regs) + " |", "|---|" + "---|" * len(regs)]
    for m in rep["models"]:
        L.append(f"| {m['name']} | " + " | ".join(f"{m['persistence']['30'][r]['identity']:.2f}"
                                                   for r in regs) + " |")
    L += ["", "## Surprise", "",
          "Score: the max NIS over 3 frames. Positives: the frames of an unphysical push. Negatives: "
          "random frames of trajectories without a push, and, separately, their landings "
          "(physics, which a model of physics should not find surprising).", "",
          "| process model | AUROC vs ordinary frames | AUROC vs landings | at the threshold catching "
          "95 % of pushes: landings flagged / ordinary frames flagged | at 5 % false alarms on "
          "ordinary frames: pushes caught / landings flagged |", "|---|---|---|---|---|"]
    for m in rep["models"]:
        s = m["surprise"]
        L.append(f"| {m['name']} | {s['auroc_vs_ordinary']:.3f} | {s['auroc_vs_landings']:.3f} | "
                 f"{s['landing_alarms_at_95pct_detect']:.3f} / {s['ordinary_alarms_at_95pct_detect']:.3f} | "
                 f"{s['detect_at_5pct_fa']:.2f} / {s['landing_alarms_at_5pct_fa']:.2f} |")
    L += ["", "## Filtering (every frame observed)", "",
          "| process model | corrected state error p50 / p90 (mm) | raw observation error p50 (mm) |",
          "|---|---|---|"]
    for m in rep["models"]:
        f = m["filtering"]
        L.append(f"| {m['name']} | {f['post_p50_mm']:.2f} / {f['post_p90_mm']:.2f} | {f['obs_p50_mm']:.2f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    help="checkpoints (default: out/models/*.pt, else the shipped release)")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--publish", action="store_true",
                    help="write results/loop.json and docs/results_loop.md (the published tables)")
    ap.add_argument("--world", default="v0", choices=sim.WORLDS, help="v1: rotation (-> loop_v1)")
    a = ap.parse_args()
    from .bench import loop_suite
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")
    paths = model_paths(a.models)
    entries = [("cv", ConstantVelocity()), ("bal_g", Ballistic()), ("ca", QuadraticFit())]
    entries += [(p.stem, load(p, dev)) for p in paths]
    models = []
    for name, pred in entries:
        m = {"name": name, **loop_suite(pred, n_test=a.n_test, n_val=a.n_val, world=a.world)}
        models.append(m)
        ids = " ".join(f"{m['persistence'][str(K)]['all']['identity']:.2f}" for K in GAPS)
        print(f"{name:>14s} {m['tuned_key']}={m['tuned']:<5g} identity K={GAPS}: {ids}  surprise "
              f"AUROC(landings) {m['surprise']['auroc_vs_landings']:.3f}  filter p50 "
              f"{m['filtering']['post_p50_mm']:.2f} mm", flush=True)
    rep = {"harness": "lrn.loop", "date": _dt.datetime.now().isoformat(timespec="minutes"),
           "n_test": a.n_test, "n_val": a.n_val, "gaps": GAPS, "world": a.world, "models": models}
    js, md = output_paths(a.publish, "loop" if a.world == "v0" else f"loop_{a.world}")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(ROOT)}, {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
