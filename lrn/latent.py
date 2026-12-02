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


N_V1 = 5                              # world v1: shape, rails here, distance to each rail, rail top


def context(p: torch.Tensor, scene: torch.Tensor, v1: bool = False,
            shape_blind: bool = False) -> torch.Tensor:
    """(B, 12) the geometry the store would show around the body: support profile, height, extent;
    (B, 17) with v1: and the body's shape (0 box, 1 sphere; zero when shape_blind), whether guide
    rails run beside it, its distance to each rail and the rails' top above its bottom."""
    low = p[:, 2] - scene[:, S["hz"]]
    xs = p[:, 0:1] + PROFILE_OFFS.to(p.device)
    prof = ((support_z(xs, scene) - low[:, None]) / 0.1).clamp(-10, 10)
    h = (height_above_support(p, scene) / 0.1).clamp(-1, 10)[:, None]
    ext = scene[:, S["hx"]:S["hz"] + 1] / 0.1
    parts = [prof, h, ext]
    if v1:
        rw = scene[:, S["rail_w"]]
        here = ((rw > 0) & (p[:, 0] < scene[:, S["x_end"]])).float()
        shape = scene[:, S["shape"]] * (0.0 if shape_blind else 1.0)
        parts += [shape[:, None], here[:, None],
                  (here * ((rw - p[:, 1]) / 0.1).clamp(0, 5))[:, None],
                  (here * ((rw + p[:, 1]) / 0.1).clamp(0, 5))[:, None],
                  (here * ((scene[:, S["rail_h"]] - low) / 0.1).clamp(-2, 2))[:, None]]
    return torch.cat(parts, dim=1)


# E2c: the physical parameters a physics-given model reads (normalised to about unit range)
PHYSICS = ("g", "vb", "mu", "e", "crr")
PHYSICS_SCALE = (10.0, 0.5, 0.5, 0.5, 0.05)


def physics_inputs(scene: torch.Tensor) -> torch.Tensor:
    return torch.stack([scene[:, S[k]] / sc for k, sc in zip(PHYSICS, PHYSICS_SCALE, strict=True)], dim=1)


class LatentNet(nn.Module):
    recurrent = True
    reads_orient = False

    def __init__(self, width: int = 128, g_given: bool = False, actions: bool = False,
                 latent: int = LATENT, world_v1: bool = False, shape_blind: bool = False,
                 physics_given: bool = False, contacts: bool = False,
                 contact_rest: bool = False, orient: bool = False):
        """contacts=True (E5, the hybrid): the filter applies rail and support contacts explicitly
        (lrn.loop.Tracker.contact) and the network models what remains; contact_rest (E5b): with the
        simulator's resting threshold on the support.
        actions=True: the model also reads the commanded velocity impulse of each frame (an
        announced push), in the head (to predict its effect) and in the memory update.
        orient=True (E8): the model also reads an observed orientation feature (3 numbers, e.g.
        lrn.toss.touch_offset), the loop's latest (lrn.loop.Tracker.orient), in both places."""
        super().__init__()
        self.g_given = g_given
        self.width = width
        self.uses_actions = actions
        self.latent = latent
        self.world_v1 = world_v1
        self.shape_blind = shape_blind
        self.physics_given = physics_given
        self.contacts = contacts
        self.contact_rest = contact_rest
        self.reads_orient = orient
        na = (3 if actions else 0) + (3 if orient else 0)
        ns = N_V1 if world_v1 else 0
        npz = len(PHYSICS) if physics_given else 0
        self.cell = nn.GRUCell(N_X + ns + (1 if g_given else 0) + npz + na, latent)
        self.head = nn.Sequential(nn.Linear(latent + 12 + ns + 3 + na, width), nn.GELU(),
                                  nn.Linear(width, width), nn.GELU(), nn.Linear(width, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @property
    def name(self) -> str:                           # the release model is always "learned"
        return "learned_phys" if self.physics_given else ("learned_g" if self.g_given else "learned")

    # E2b: a per-installation starting memory. h0_table (groups, latent) and h0_group (the group of
    # each row of the next batch) are plain attributes (not in the state dict, so every checkpoint
    # loads as before); without them a track starts from zero.
    h0_table = None
    h0_group = None
    # E2c: identified physical parameters per installation (normalised, like physics_inputs), read in
    # place of the scene's physics columns; plain attributes as well
    phys_table = None
    phys_group = None

    # E5: the contact parameters per installation, e_table (groups, 4): the rail and support
    # restitution (logits) and the rail and support offsets (cm; the contact geometry as the sensor
    # sees it: the rails' face further out, the support higher), and e_group; without them, the
    # scene's e (the simulator's truth) for both contacts and no offsets (also for the rows whose group
    # is -1: simulated sequences mixed into a fine-tune)
    e_table = None
    e_group = None

    def contact_params(self, scene: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """-> (e_rail, e_support, rail offset (m), support offset (m)), one per row."""
        z = torch.zeros_like(scene[:, 0])
        if self.e_table is None:
            return scene[:, S["e"]], scene[:, S["e"]], z, z
        g = self.e_group if self.e_group is not None and len(self.e_group) == len(scene) \
            else torch.zeros(len(scene), dtype=torch.long)
        sim_row = (g < 0).to(scene.device)                    # group -1: a simulated row, the scene's truth
        t = self.e_table[g.clamp(min=0)].to(scene.device)
        e_sc = scene[:, S["e"]]
        return (torch.where(sim_row, e_sc, torch.sigmoid(t[:, 0])),
                torch.where(sim_row, e_sc, torch.sigmoid(t[:, 1])),
                torch.where(sim_row, z, 0.01 * t[:, 2]), torch.where(sim_row, z, 0.01 * t[:, 3]))

    def init_latent(self, n: int, device) -> torch.Tensor:
        if self.h0_table is not None and self.h0_group is not None and len(self.h0_group) == n:
            return self.h0_table[self.h0_group].to(device) + 0.0
        return torch.zeros(n, self.latent, device=device)

    def update_latent(self, h, innov, seen, p, v, scene, action=None, orient=None):
        """innov: (B, 3) normalised innovation y / sqrt(S) (ignored where not seen)."""
        x = [torch.where(seen[:, None], innov.clamp(-5, 5), torch.zeros_like(innov)),
             seen[:, None].float(), v, context(p, scene, self.world_v1, self.shape_blind)]
        if self.g_given:
            x.append(scene[:, S["g"]:S["g"] + 1] / 10.0)
        if self.physics_given:                          # E2c: the installation's physical parameters
            if self.phys_table is not None and self.phys_group is not None and len(self.phys_group) == len(v):
                x.append(self.phys_table[self.phys_group].to(v.device))     # identified per installation
            else:
                x.append(physics_inputs(scene))
        if self.uses_actions:
            x.append(action if action is not None else torch.zeros_like(v))
        if self.reads_orient:
            x.append(orient if orient is not None else torch.zeros_like(v))
        return self.cell(torch.cat(x, dim=1), h)

    def accel_latent(self, h, p, v, scene, action=None, orient=None):
        from .model import A_SCALE, LOG_SIG_RANGE, soft_range
        x = [h, context(p, scene, self.world_v1, self.shape_blind), v]
        if self.uses_actions:
            x.append(action if action is not None else torch.zeros_like(v))
        if self.reads_orient:
            x.append(orient if orient is not None else torch.zeros_like(v))
        out = self.head(torch.cat(x, dim=1))
        return out[:, :3] * A_SCALE, torch.exp(soft_range(out[:, 3:6], *LOG_SIG_RANGE))

    def accel(self, hist, v, scene):                 # not used: the loop calls accel_latent
        raise NotImplementedError("LatentNet runs inside the loop (lrn.loop.Tracker)")
