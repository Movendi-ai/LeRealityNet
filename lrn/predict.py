"""Predictors and the one rollout they all share.

A predictor is a process model: given the recent position history (observed, then its own
predictions once rolled), the body's context and the current velocity, it returns the acceleration
of the next frame and, if it has one, a per-axis sigma of that acceleration. `rollout` integrates
p' = p + v dt + a dt^2 / 2, v' = v + a dt for H frames, so CV, ballistic and the network are scored
through the same integrator. The (acceleration, sigma) pair is exactly what a Kalman filter's
predict step takes as control input and process noise Q, so a trained model can drive one.

A predictor may also estimate the start: `init_state` returns position and velocity corrections
with their sigmas (the last observation carries the sensor noise; the least-squares slope of the last
4 frames is the velocity 1.5 frames ago, which lags by a * 1.5 dt under an acceleration a).

Position sigma at horizon h (derived): an acceleration error held
from step k to h displaces by sigma_k dt^2 (h - k + 1/2); taken as fully correlated over the rollout,
so with a constant sigma the horizon-h sigma is sigma (h dt)^2 / 2, and the same head is the filter's Q.
With a start estimate the position sigma is sigma_p + sigma_v h dt + the acceleration term (all
correlated); without one the observation noise is added in quadrature.
"""
from __future__ import annotations

from typing import Protocol

import torch

from .sim import DT, S

T = 32                   # frames of history every batch carries (the latest is "now"); a predictor
                         # reads only the last frames it needs, so all are scored on the same windows
SIGMA_OBS = 0.0013       # m, per-axis position noise of an observation
SIGMA_FLOOR = 1e-4       # m, numerical floor of a position sigma
PROFILE_OFFS = (torch.arange(8, dtype=torch.float32) - 3.5) * 0.032  # support samples along x, m


def n_in(hist_len: int) -> int:
    """history (hist_len - 1 relative positions), support profile (8), height above support, extent."""
    return (hist_len - 1) * 3 + 8 + 1 + 3


N_IN = n_in(8)

class Predictor(Protocol):
    name: str

    def accel(self, hist: torch.Tensor, v: torch.Tensor, scene: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    # optional: def init_state(hist, scene) -> (dp, sigma_p, dv, sigma_v) corrects the start
    # (the last observed position and the least-squares velocity) and gives its uncertainty


def support_z(x: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
    x_end = scene[:, S["x_end"]].unsqueeze(-1) if x.dim() == 2 else scene[:, S["x_end"]]
    z_floor = scene[:, S["z_floor"]].unsqueeze(-1) if x.dim() == 2 else scene[:, S["z_floor"]]
    return torch.where(x < x_end, torch.zeros_like(x), z_floor)


def height_above_support(p: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
    return p[:, 2] - scene[:, S["hz"]] - support_z(p[:, 0], scene)


def features(hist: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
    """(B, L, 3) positions -> (B, n_in(L)) network input. Nothing hidden is read: only the geometry
    a 3-D map of the scene would show (support under and around the body, the body's extent)."""
    p = hist[:, -1]
    rel = (hist[:, :-1] - p[:, None]).reshape(len(p), -1) / 0.05
    low = p[:, 2] - scene[:, S["hz"]]
    xs = p[:, 0:1] + PROFILE_OFFS.to(p.device)
    prof = ((support_z(xs, scene) - low[:, None]) / 0.1).clamp(-10, 10)
    h = (height_above_support(p, scene) / 0.1).clamp(-1, 10)[:, None]
    ext = scene[:, S["hx"]:S["hz"] + 1] / 0.1
    return torch.cat([rel, prof, h, ext], dim=1)


def ls_velocity(hist: torch.Tensor, n: int = 4) -> torch.Tensor:
    """Least-squares slope of the last n positions (a simple tracker's velocity estimate)."""
    t = torch.arange(n, dtype=hist.dtype, device=hist.device) - (n - 1) / 2
    w = t / (t * t).sum()
    return (hist[:, -n:] * w[None, :, None]).sum(1) / DT


def rollout(pred: Predictor, hist: torch.Tensor, scene: torch.Tensor, horizon: int,
            act_hist: torch.Tensor | None = None, act_future: torch.Tensor | None = None,
            r_support: torch.Tensor | None = None,
            orient: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """-> means (B, H, 3) and position sigmas (B, H, 3) (None for predictors without a variance).
    r_support: (B,) how far each body reaches below its centre, for a model with E5's contact layer
    (E6: from an observed orientation); default its half-height. orient (E8): the observed
    orientation feature over the history (B, T, 3), held through the forecast (lrn.loop.Tracker)."""
    if getattr(pred, "recurrent", False):          # a latent model predicts through its own loop
        from .loop import Tracker
        trk = Tracker(pred, hist, scene, act_hist=act_hist, r_support=r_support, orient=orient)
        unseen = torch.zeros(len(hist), dtype=torch.bool, device=hist.device)
        means, sigmas = [], []
        for k in range(horizon):
            trk.predict(None if act_future is None else act_future[:, k])
            means.append(trk.p)
            sigmas.append(torch.sqrt(trk.P00 + SIGMA_FLOOR ** 2))
            trk.correct(trk.p, unseen)
        return torch.stack(means, 1), torch.stack(sigmas, 1)
    p, v = hist[:, -1], ls_velocity(hist)
    sig_p = sig_v = None
    if hasattr(pred, "init_state"):
        dp, sig_p, dv, sig_v = pred.init_state(hist, scene)
        p, v = p + dp, v + dv
    means, sigmas = [], []
    for _ in range(horizon):
        a, s = pred.accel(hist, v, scene)
        p = p + v * DT + 0.5 * a * DT * DT
        v = v + a * DT
        hist = torch.cat([hist[:, 1:], p[:, None]], dim=1)
        means.append(p)
        if s is not None:
            sigmas.append(s)
    mean = torch.stack(means, 1)
    if not sigmas:
        return mean, None
    sa = torch.stack(sigmas, 1)                                     # (B, H, 3) accel sigmas
    h = torch.arange(1, horizon + 1, device=hist.device, dtype=hist.dtype)
    w = (h[:, None] - h[None, :] + 0.5).clamp(min=0) * (h[:, None] >= h[None, :]) * DT * DT
    pos_sig = torch.einsum("hk,bkc->bhc", w, sa)
    if sig_p is not None:                   # start errors, correlated: sigma_p + sigma_v h dt
        pos_sig = pos_sig + sig_p[:, None] + sig_v[:, None] * (h * DT)[None, :, None]
        return mean, torch.sqrt(pos_sig ** 2 + SIGMA_FLOOR ** 2)
    return mean, torch.sqrt(pos_sig ** 2 + SIGMA_OBS ** 2)


def gaussian_nll(mean: torch.Tensor, sigma: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    e = truth - mean
    return (e * e / (2 * sigma * sigma) + torch.log(sigma)).mean()


# --- baselines -----------------------------------------------------------------------------------

def poly_fit_pinv(n: int, degree: int) -> torch.Tensor:
    """(degree + 1, n) least-squares operator: positions of the last n frames -> position,
    velocity[, acceleration] at "now" (t = 0)."""
    t = (torch.arange(n, dtype=torch.float64) - (n - 1)) * DT
    cols = [torch.ones_like(t), t] + ([0.5 * t * t] if degree == 2 else [])
    return torch.linalg.pinv(torch.stack(cols, 1)).float()


def poly_fit(hist: torch.Tensor, n: int, degree: int) -> torch.Tensor:
    """Least-squares polynomial fit of the last n positions, evaluated at "now" (t = 0).
    -> (B, degree + 1, 3): position, velocity[, acceleration]."""
    t = (torch.arange(n, dtype=torch.float64) - (n - 1)) * DT
    cols = [torch.ones_like(t), t] + ([0.5 * t * t] if degree == 2 else [])
    pinv = torch.linalg.pinv(torch.stack(cols, 1)).float().to(hist.device)
    return torch.einsum("kn,bnc->bkc", pinv, hist[:, -n:])


class ConstantVelocity:
    """Constant velocity, a = 0, started from a least-squares line through the last n positions
    (n chosen on validation: `python -m lrn.baselines`)."""
    name = "cv"

    def __init__(self, n: int = 16):
        self.n = n

    def accel(self, hist, v, scene):
        return torch.zeros_like(v), None

    def init_state(self, hist, scene):
        c = poly_fit(hist, self.n, 1)
        return c[:, 0] - hist[:, -1], None, c[:, 1] - ls_velocity(hist), None


class Ballistic:
    """Ballistic(g): a = (0, 0, -g) while the body's lowest face is more than one
    32 mm cell above the support under it, 0 otherwise; no contact response (it falls through).
    Given the trajectory's TRUE g (it reads the hidden physics: a reference row, not a candidate).
    Started from a least-squares fit of the last n positions with the known gravity removed while
    airborne (n chosen on validation)."""
    name = "bal_g"
    cell = 0.032

    def __init__(self, n: int = 16):
        self.n = n

    def init_state(self, hist, scene):
        n = self.n
        t = (torch.arange(n, dtype=hist.dtype, device=hist.device) - (n - 1)) * DT
        airborne = (height_above_support(hist[:, -1], scene) > self.cell)[:, None]
        g = torch.where(airborne, scene[:, S["g"]:S["g"] + 1], torch.zeros_like(airborne, dtype=hist.dtype))
        z_corr = hist[:, -n:, 2] + 0.5 * g * (t * t)[None]         # remove the known fall
        h = torch.cat([hist[:, -n:, :2], z_corr[..., None]], -1)
        c = poly_fit(h, n, 1)
        return c[:, 0] - hist[:, -1], None, c[:, 1] - ls_velocity(hist), None

    def accel(self, hist, v, scene):
        a = torch.zeros_like(v)
        airborne = height_above_support(hist[:, -1], scene) > self.cell
        a[:, 2] = torch.where(airborne, -scene[:, S["g"]], torch.zeros_like(a[:, 2]))
        return a, None


class QuadraticFit:
    """Constant acceleration from a least-squares quadratic fit of the last n positions (n = 32,
    chosen on validation by `python -m lrn.baselines`): the classical
    way to estimate an unknown gravity on the fly (no learning, no contact model). The fit's position
    and velocity at "now" also replace the start, like a learned start estimate would."""
    name = "ca"

    def __init__(self, n: int = 32):                           # n chosen on validation
        self.n = n
        t = (torch.arange(n, dtype=torch.float64) - (n - 1)) * DT      # ..., -dt, 0
        A = torch.stack([torch.ones_like(t), t, 0.5 * t * t], 1)       # p0, v, a
        self.pinv = torch.linalg.pinv(A).float()                        # (3, n)

    def _fit(self, hist: torch.Tensor) -> torch.Tensor:
        return torch.einsum("kn,bnc->bkc", self.pinv.to(hist.device), hist[:, -self.n:])

    def accel(self, hist, v, scene):
        return self._fit(hist)[:, 2], None

    def init_state(self, hist, scene):
        c = self._fit(hist)
        return c[:, 0] - hist[:, -1], None, c[:, 1] - ls_velocity(hist), None
