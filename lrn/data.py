"""Episodes on the device, sampled as (trajectory, frame) windows; regimes for the tables.

Trajectories stay whole (16 k x 180 x 3 float32 = 35 MB) and windows are gathered per batch, so
the window dataset (millions of samples) is never materialised.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .predict import SIGMA_OBS, T
from .sim import Episodes

H_EVAL = 30  # 0.5 s, the long evaluation horizon
REGIMES = ("free", "landing", "bounce", "belt", "rest")


@dataclass
class Batch:
    hist: torch.Tensor    # (B, T, 3) observed (noisy) positions, t-T+1 .. t
    future: torch.Tensor  # (B, H, 3) truth positions, t+1 .. t+H
    scene: torch.Tensor   # (B, n_scene)
    traj: torch.Tensor    # (B,)
    t: torch.Tensor       # (B,)
    act_hist: torch.Tensor | None = None    # (B, T, 3) commanded velocity impulses over the history
    act_future: torch.Tensor | None = None  # (B, H, 3) ... over the forecast horizon
    orient_hist: torch.Tensor | None = None  # (B, T, 3) E8: the observed orientation feature over the history


class EpisodeSet:
    def __init__(self, ep: Episodes, device: torch.device, noise_seed: int | None = None,
                 sensor: str = "ideal"):
        """sensor "matched": the real rig's measured statistics instead of the ideal sensor (white
        noise, every frame): 1 mm white noise plus a slow drift (Ornstein-Uhlenbeck, 4 mm, 1 s), one
        fixed draw; the loop sees every other frame (30 fps) and its filter assumes a 10 mm std, as on
        real takes (lrn.sim2real's protocol-matched benchmark)."""
        self.device = device
        self.pos = torch.from_numpy(ep.pos).to(device)
        self.contact = torch.from_numpy(ep.contact).to(device)
        self.scene = torch.from_numpy(ep.scene).to(device)
        o = getattr(ep, "orient", None)                 # E8: (N, F, 3) an orientation feature
        self.orient = None if o is None else torch.from_numpy(np.asarray(o, np.float32)).to(device)
        self.n, self.frames = ep.pos.shape[:2]
        kf = ep.kick_frame if ep.kick_frame is not None else np.full(self.n, -1)
        kdv = ep.kick_dv if ep.kick_dv is not None else np.zeros((self.n, 3), np.float32)
        self.kick_frame = torch.from_numpy(np.asarray(kf)).to(device)
        self.kick_dv = torch.from_numpy(np.asarray(kdv, np.float32)).to(device)
        # a fixed noise draw (val/test: every run scores the same observations); None = redraw per batch
        self.obs = None
        self.every, self.R = 1, None
        self.h_max = H_EVAL          # the longest horizon a window must leave room for (training sets it)
        if sensor == "matched":
            rng = np.random.default_rng(0 if noise_seed is None else noise_seed)
            a = np.exp(-1.0 / 60.0)
            drift = np.empty_like(ep.pos)
            drift[:, 0] = rng.normal(0, 0.004, drift[:, 0].shape)
            for f in range(1, self.frames):
                drift[:, f] = (a * drift[:, f - 1]
                               + np.sqrt(1 - a * a) * rng.normal(0, 0.004, drift[:, f].shape))
            noisy = ep.pos + drift + rng.normal(0, 0.001, ep.pos.shape)
            self.obs = torch.from_numpy(noisy.astype(np.float32)).to(device)
            self.every, self.R = 2, 0.01 ** 2
        elif noise_seed is not None:
            rng = np.random.default_rng(noise_seed)
            self.obs = self.pos + torch.from_numpy(
                rng.normal(0, SIGMA_OBS, ep.pos.shape).astype(np.float32)).to(device)

    @property
    def t_range(self) -> tuple[int, int]:
        return T - 1, self.frames - 1 - max(H_EVAL, self.h_max)

    def sample_index(self, b: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = self.t_range
        traj = torch.randint(0, self.n, (b,), generator=gen)
        t = torch.randint(lo, hi + 1, (b,), generator=gen)
        return traj.to(self.device), t.to(self.device)

    def batch(self, traj: torch.Tensor, t: torch.Tensor, horizon: int) -> Batch:
        back = torch.arange(-T + 1, 1, device=self.device)
        ahead = torch.arange(1, horizon + 1, device=self.device)
        hist = self.pos[traj[:, None], t[:, None] + back]
        if self.obs is None:
            hist = hist + torch.randn_like(hist) * SIGMA_OBS
        else:
            hist = self.obs[traj[:, None], t[:, None] + back]
        future = self.pos[traj[:, None], t[:, None] + ahead]
        act_hist = self.action_at(traj[:, None], t[:, None] + back)
        act_future = self.action_at(traj[:, None], t[:, None] + ahead)
        o_hist = None if self.orient is None else self.orient[traj[:, None], t[:, None] + back]
        return Batch(hist, future, self.scene[traj], traj, t, act_hist, act_future, o_hist)

    def action_at(self, traj: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Commanded velocity impulse (m/s) applied at frame t: the push, when it is announced.
        Shapes broadcast: traj and t of the same shape -> (..., 3)."""
        hit = (self.kick_frame[traj] == t)[..., None]
        return torch.where(hit, self.kick_dv[traj], torch.zeros_like(self.kick_dv[traj]))

    def obs_at(self, traj: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B, 3) observations at frames t (a fresh noise draw when the set has no fixed one)."""
        if self.obs is not None:
            return self.obs[traj, t]
        return self.pos[traj, t] + torch.randn(len(traj), 3, device=self.device) * SIGMA_OBS

    def regime(self, traj: torch.Tensor, t: torch.Tensor, horizon: int) -> torch.Tensor:
        """Per sample, over frames t .. t+h, from the truth:
        free = never on a support; landing = airborne at t, on a support within h;
        rest = on a support throughout and moving < 2 cm/s; belt = on a support throughout, moving;
        bounce = the rest (on a support at t, airborne later)."""
        span = torch.arange(0, horizon + 1, device=self.device)
        c = self.contact[traj[:, None], t[:, None] + span]
        p = self.pos[traj[:, None], t[:, None] + span]
        speed = (p[:, 1:] - p[:, :-1]).norm(dim=-1).amax(1) * 60.0
        r = torch.full((len(traj),), REGIMES.index("bounce"), device=self.device)
        r[~c.any(1)] = REGIMES.index("free")
        r[(~c[:, 0]) & c.any(1)] = REGIMES.index("landing")
        allc = c.all(1)
        r[allc] = REGIMES.index("belt")
        r[allc & (speed < 0.02)] = REGIMES.index("rest")
        return r
