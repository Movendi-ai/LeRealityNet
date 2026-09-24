"""DynamicsNet: the learned process model (translation only).

history (7 x 3 relative positions) + support profile (8) + height above support (1) + extent (3)
[+ g / 10 for the "g given" ceiling] -> Linear, GELU, Linear, GELU ->
(a, log sigma_a, dp, log sigma_p, dv, log sigma_v): the acceleration of the next frame with its
sigma (the Q), and corrections of the rollout's start position and velocity with their sigmas (used
once, at step 0: the network is also the state estimator of the open-loop rollout).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .predict import features, n_in
from .sim import S

OUT = Path(__file__).resolve().parent.parent / "out"

A_SCALE = 10.0            # the head's a is in units of 10 m/s^2
P_SCALE = 0.01            # dp in cm
V_SCALE = 1.0             # dv in m/s
LOG_SIG_RANGE = (-4.0, 3.0)  # sigma_a in 0.018 .. 20 m/s^2
LOG_SIGP_RANGE = (-9.0, -3.0)  # sigma_p in 0.12 .. 50 mm
LOG_SIGV_RANGE = (-7.0, 1.0)  # sigma_v in 0.001 .. 2.7 m/s
N_OUT = 18


def soft_range(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Squash to (lo, hi) smoothly. A hard clamp has zero gradient outside its range, so a head that
    starts there (a zero-initialised output below a range of negative logs) never moves."""
    return lo + (hi - lo) * torch.sigmoid(x)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DynamicsNet(nn.Module):
    def __init__(self, width: int = 128, g_given: bool = False, hist_len: int = 32):
        super().__init__()
        self.g_given = g_given
        self.width = width
        self.hist_len = hist_len
        n = n_in(hist_len) + (1 if g_given else 0)
        self.body = nn.Sequential(nn.Linear(n, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, N_OUT))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    @property
    def name(self) -> str:
        return "learned_g" if self.g_given else "learned"

    def forward(self, hist: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        x = features(hist[:, -self.hist_len:], scene)
        if self.g_given:
            x = torch.cat([x, scene[:, S["g"]:S["g"] + 1] / 10.0], dim=1)
        return self.body(x)

    def accel(self, hist: torch.Tensor, v: torch.Tensor, scene: torch.Tensor):
        out = self(hist, scene)
        return out[:, :3] * A_SCALE, torch.exp(soft_range(out[:, 3:6], *LOG_SIG_RANGE))

    def init_state(self, hist: torch.Tensor, scene: torch.Tensor):
        out = self(hist, scene)
        return (out[:, 6:9] * P_SCALE, torch.exp(soft_range(out[:, 9:12], *LOG_SIGP_RANGE)),
                out[:, 12:15] * V_SCALE, torch.exp(soft_range(out[:, 15:18], *LOG_SIGV_RANGE)))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints"


def default_checkpoint() -> Path:
    """Your own trained model if there is one, else the shipped v1 checkpoint."""
    mine = OUT / "models" / "learned_s0.pt"
    return mine if mine.exists() else CHECKPOINTS / "lrn-v1-s0.pt"


def load(path: str | Path, device: torch.device) -> DynamicsNet:
    ck = torch.load(path, map_location=device)
    net = DynamicsNet(width=ck.get("width", 128), g_given=ck["g_given"],
                      hist_len=ck.get("hist_len", 8)).to(device)
    net.load_state_dict(ck["state"])
    return net.eval()
