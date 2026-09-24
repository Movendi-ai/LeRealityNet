"""DynamicsNet: the learned process model (translation only).

history (7 x 3 relative positions) + support profile (8) + height above support (1) + extent (3)
[+ g / 10 for the "g given" ceiling] -> Linear 128, GELU, Linear 128, GELU -> (a, log sigma_a).
"""
from __future__ import annotations

import torch
from torch import nn

from .predict import N_IN, features
from .sim import S

A_SCALE = 10.0            # the head's a is in units of 10 m/s^2
LOG_SIG_RANGE = (-4.0, 3.0)  # sigma_a in 0.018 .. 20 m/s^2


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DynamicsNet(nn.Module):
    def __init__(self, width: int = 128, g_given: bool = False):
        super().__init__()
        self.g_given = g_given
        n_in = N_IN + (1 if g_given else 0)
        self.body = nn.Sequential(nn.Linear(n_in, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, 6))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    @property
    def name(self) -> str:
        return "learned_g" if self.g_given else "learned"

    def accel(self, hist: torch.Tensor, v: torch.Tensor, scene: torch.Tensor):
        x = features(hist, scene)
        if self.g_given:
            x = torch.cat([x, scene[:, S["g"]:S["g"] + 1] / 10.0], dim=1)
        out = self.body(x)
        a = out[:, :3] * A_SCALE
        sig = torch.exp(out[:, 3:].clamp(*LOG_SIG_RANGE))
        return a, sig


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
