"""DynamicsNet (v1, v1.1): the window-MLP process model (translation only).

history (31 x 3 relative positions) + support profile (8) + height above support (1) + extent (3)
[+ g / 10 for the "g given" ceiling] -> Linear, GELU, Linear, GELU ->
(a, log sigma_a, dp, log sigma_p, dv, log sigma_v): the acceleration of the next frame with its
sigma (the Q), and corrections of the rollout's start position and velocity with their sigmas (used
once, at step 0: the network is also the state estimator of the open-loop rollout).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .predict import features, n_in, poly_fit_pinv
from .sim import DT, S

OUT = Path(__file__).resolve().parent.parent / "out"          # models you train, scratch
RESULTS = OUT.parent / "results"                               # the benchmark jsons (tracked)

A_SCALE = 10.0            # the head's a is in units of 10 m/s^2
P_SCALE = 0.01            # dp in cm
V_SCALE = 1.0             # dv in m/s
LOG_SIG_RANGE = (-4.0, 3.0)  # sigma_a in 0.018 .. 20 m/s^2
LOG_SIGP_RANGE = (-9.0, -3.0)  # sigma_p in 0.12 .. 50 mm
LOG_SIGV_RANGE = (-7.0, 1.0)  # sigma_v in 0.001 .. 2.7 m/s
N_OUT = 18
FIT_WINDOWS = (16, 32)
N_FIT = len(FIT_WINDOWS) * 12      # per window: position offset, velocity, acceleration, residual rms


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
    def __init__(self, width: int = 128, g_given: bool = False, hist_len: int = 32,
                 fit_inputs: bool = False, residual: bool = False):
        """fit_inputs: also read the least-squares quadratic fits of the last 16 and 32 positions
        (position offset, velocity, acceleration, residual rms): a physics-informed input.
        residual: the acceleration head is a correction added to the 32-frame fit's acceleration."""
        super().__init__()
        self.g_given = g_given
        self.width = width
        self.hist_len = hist_len
        self.fit_inputs = fit_inputs or residual
        self.residual = residual
        n = n_in(hist_len) + (1 if g_given else 0) + (N_FIT if self.fit_inputs else 0)
        for k in FIT_WINDOWS:
            self.register_buffer(f"pinv{k}", poly_fit_pinv(k, 2), persistent=False)
        self.body = nn.Sequential(nn.Linear(n, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, N_OUT))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    @property
    def name(self) -> str:
        return "learned_mlp_g" if self.g_given else "learned_mlp"   # v2 (LatentNet) is "learned"

    def fits(self, hist: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """{n: (coefficients (B, 3, 3): position, velocity, acceleration at now; residual rms (B, 3))}"""
        out = {}
        for k in FIT_WINDOWS:
            h = hist[:, -k:]
            c = torch.einsum("kn,bnc->bkc", getattr(self, f"pinv{k}"), h)
            t = (torch.arange(k, dtype=h.dtype, device=h.device) - (k - 1)) * DT
            recon = c[:, 0:1] + c[:, 1:2] * t[None, :, None] + 0.5 * c[:, 2:3] * (t * t)[None, :, None]
            out[k] = (c, ((h - recon).pow(2).mean(1) + 1e-12).sqrt())   # finite gradient at 0
        return out

    def forward(self, hist: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        return self._forward(hist, scene)[0]

    def _forward(self, hist: torch.Tensor, scene: torch.Tensor):
        x = features(hist[:, -self.hist_len:], scene)
        fits = None
        if self.fit_inputs:
            fits = self.fits(hist)
            extra = []
            for k in FIT_WINDOWS:
                c, rms = fits[k]
                extra += [(c[:, 0] - hist[:, -1]) / 0.01, c[:, 1], c[:, 2] / 10.0,
                          (rms / 0.002).clamp(max=50.0).log1p()]
            x = torch.cat([x] + extra, dim=1)
        if self.g_given:
            x = torch.cat([x, scene[:, S["g"]:S["g"] + 1] / 10.0], dim=1)
        return self.body(x), fits

    def accel(self, hist: torch.Tensor, v: torch.Tensor, scene: torch.Tensor):
        out, fits = self._forward(hist, scene)
        a = out[:, :3] * A_SCALE
        if self.residual:
            a = a + fits[32][0][:, 2]
        return a, torch.exp(soft_range(out[:, 3:6], *LOG_SIG_RANGE))

    def init_state(self, hist: torch.Tensor, scene: torch.Tensor):
        out, _ = self._forward(hist, scene)
        return (out[:, 6:9] * P_SCALE, torch.exp(soft_range(out[:, 9:12], *LOG_SIGP_RANGE)),
                out[:, 12:15] * V_SCALE, torch.exp(soft_range(out[:, 15:18], *LOG_SIGV_RANGE)))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


CHECKPOINTS = Path(__file__).resolve().parent.parent / "checkpoints" / "v3"     # v3: the real-data results
RELEASE = CHECKPOINTS.parent / "v3-actions"   # the current release: v3's recipe, reading announced actions
RELEASE_GLOB = "v3_actions_s[0-9].pt"  # its three seeds
V21 = CHECKPOINTS.parent / "v2.1" / "learned_s0.pt"   # an earlier release (world v0 only)


def default_checkpoint() -> Path:
    """Your own trained model if there is one, else the shipped release (v3-actions, seed 0)."""
    mine = OUT / "models" / "learned_s0.pt"
    return mine if mine.exists() else RELEASE / "v3_actions_s0.pt"


def model_paths(given: list[str] | None) -> list[Path]:
    """The checkpoints a harness scores: the ones given, else your trained models in out/models,
    else the shipped release's. Always printed, so a run never silently scores other models."""
    if given is not None:
        paths = [Path(p) for p in given]
    else:
        paths = sorted((OUT / "models").glob("*.pt")) or sorted(RELEASE.glob(RELEASE_GLOB))
    print("models:", ", ".join(str(p) for p in paths) or "(none: baselines only)", flush=True)
    return paths


def output_paths(publish: bool, name: str) -> tuple[Path, Path]:
    """Where a harness writes its json and table. By default into out/results/ (yours, untracked);
    with --publish into results/ and docs/ (the published tables, tracked in git)."""
    table = f"results{'' if name == 'gate' else '_' + name}.md"
    if publish:
        js, md = RESULTS / f"{name}.json", RESULTS.parent / "docs" / table
    else:
        js, md = OUT / "results" / f"{name}.json", OUT / "results" / table
    js.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    return js, md


def load(path: str | Path, device: torch.device) -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=True)     # tensors and plain data only
    if ck.get("arch") == "latent":
        from .latent import LatentNet
        net = LatentNet(width=ck.get("width", 128), g_given=ck["g_given"],
                        actions=ck.get("actions", False), latent=ck.get("latent", 64),
                        world_v1=ck.get("world_v1", False),
                        shape_blind=ck.get("shape_blind", False),
                        physics_given=ck.get("physics_given", False),
                        contacts=ck.get("contacts", False),
                        contact_rest=ck.get("contact_rest", False),
                        orient=ck.get("orient", False)).to(device)
        net.load_state_dict(ck["state"])
        if "e_table" in ck:                                # E5: identified per-installation contact params
            net.e_table = ck["e_table"].to(device)
        if "h0_table" in ck:                               # E2b: per-installation starting memories
            net.h0_table = ck["h0_table"].to(device)
        if "phys_table" in ck:                             # E2c: identified physics per installation
            net.phys_table = ck["phys_table"].to(device)
        return net.eval()
    net = DynamicsNet(width=ck.get("width", 128), g_given=ck["g_given"], hist_len=ck.get("hist_len", 8),
                      fit_inputs=ck.get("fit_inputs", False), residual=ck.get("residual", False)).to(device)
    net.load_state_dict(ck["state"])
    return net.eval()
