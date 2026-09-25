"""LatentNet: a process model with a compact, persistent latent state per body (no history replay).

Every frame the body's latent h (64 floats) is updated from what the loop just learned about it:
the normalised innovation of the observation (zero when the body is hidden, with a "seen" flag),
the filter's velocity, and the geometry around it. The acceleration and its sigma are read from h
and the local geometry. Nothing re-reads past positions: whatever the model needs from the past
(the trajectory's gravity, how bouncy the body is, whether the belt carries it) has to be carried
in h. That is the reality-model draft's test ("prediction without replaying the history of
inputs"), and a linear probe of h for the hidden physics (`lrn/probe.py`) measures which of those
variables are linearly decodable from it.

    python -m lrn.train --arch latent --seed 0
"""
from __future__ import annotations

import torch
from torch import nn

from .predict import PROFILE_OFFS, height_above_support, support_z
from .sim import S

LATENT = 64
N_X = 3 + 1 + 3 + 8 + 1 + 3          # innovation, seen, velocity, support profile, height, extent


def context(p: torch.Tensor, scene: torch.Tensor, shape: bool = False) -> torch.Tensor:
    """(B, 12) the geometry the store would show around the body: support profile, height, extent;
    (B, 13) with shape=True: and the body's shape (0 box, 1 sphere; world v1)."""
    low = p[:, 2] - scene[:, S["hz"]]
    xs = p[:, 0:1] + PROFILE_OFFS.to(p.device)
    prof = ((support_z(xs, scene) - low[:, None]) / 0.1).clamp(-10, 10)
    h = (height_above_support(p, scene) / 0.1).clamp(-1, 10)[:, None]
    ext = scene[:, S["hx"]:S["hz"] + 1] / 0.1
    parts = [prof, h, ext] + ([scene[:, S["shape"]:S["shape"] + 1]] if shape else [])
    return torch.cat(parts, dim=1)


class LatentNet(nn.Module):
    recurrent = True

    def __init__(self, width: int = 128, g_given: bool = False, actions: bool = False,
                 latent: int = LATENT, shape_aware: bool = False):
        """actions=True: the model also reads the commanded velocity impulse of each frame (an
        announced push), in the head (to predict its effect) and in the memory update."""
        super().__init__()
        self.g_given = g_given
        self.width = width
        self.uses_actions = actions
        self.latent = latent
        self.shape_aware = shape_aware
        na = 3 if actions else 0
        ns = 1 if shape_aware else 0
        self.cell = nn.GRUCell(N_X + ns + (1 if g_given else 0) + na, latent)
        self.head = nn.Sequential(nn.Linear(latent + 12 + ns + 3 + na, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @property
    def name(self) -> str:                           # the release model is always "learned"
        return "learned_g" if self.g_given else "learned"

    def init_latent(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, self.latent, device=device)

    def update_latent(self, h, innov, seen, p, v, scene, action=None):
        """innov: (B, 3) normalised innovation y / sqrt(S) (ignored where not seen)."""
        x = [torch.where(seen[:, None], innov.clamp(-5, 5), torch.zeros_like(innov)),
             seen[:, None].float(), v, context(p, scene, self.shape_aware)]
        if self.g_given:
            x.append(scene[:, S["g"]:S["g"] + 1] / 10.0)
        if self.uses_actions:
            x.append(action if action is not None else torch.zeros_like(v))
        return self.cell(torch.cat(x, dim=1), h)

    def accel_latent(self, h, p, v, scene, action=None):
        from .model import A_SCALE, LOG_SIG_RANGE, soft_range
        x = [h, context(p, scene, self.shape_aware), v]
        if self.uses_actions:
            x.append(action if action is not None else torch.zeros_like(v))
        out = self.head(torch.cat(x, dim=1))
        return out[:, :3] * A_SCALE, torch.exp(soft_range(out[:, 3:6], *LOG_SIG_RANGE))

    def accel(self, hist, v, scene):                 # not used: the loop calls accel_latent
        raise NotImplementedError("LatentNet runs inside the loop (lrn.loop.Tracker)")
