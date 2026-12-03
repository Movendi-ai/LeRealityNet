"""v5: the rig's physics plus a learned residual, trained end to end on real windows.

The recipe of the team's ContactSwitchReal (PhI_iMODE, `contact_switch/real/`) on our physics: a torch
port of the fitted simulator (`conveyor.RigPhysics`: world v1's sphere between rails, restitution,
Coulomb friction with spin toward the belt, rolling resistance), its path started at the observation,
and a residual acceleration from a small network that reads the last 16 frames. The simulator's
numbers per object start from `conveyor.fit_rig` on the training split and are trained with the
network. The belt speed is estimated per window from the track's own past (pre-registered in
docs/design.md, "v5, physics plus a residual").

    python -m lrn.residual train --seed 0                  # the release's training split
    python -m lrn.residual train --seed 0 --fixed-belt     # the ablation
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import conveyor as C
from . import sim

HIST = 16                    # history frames at 60 Hz (the team's)
HIST_DIM = 7                 # position relative to the anchor, velocity, quality
N_OBJ = 3                    # the release's object codes: red ball, yellow ball, egg
ACCEL_MAX = 2.0              # m/s^2, the residual's bound (the team's)
SUBSTEPS = sim.SUBSTEPS      # 240 Hz, as the fitted simulator
BELT_PRIOR = 10.0            # frames of weight on the training split's belt speed
RIDE_GAP = 1.0 / 3.0         # s between the two ends of a riding-speed measurement (10 frames at 30 fps)
G = 9.81


# ---------------------------------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------------------------------
def belt_estimates(tr: C.Track, vb0: float) -> np.ndarray:
    """Per anchor: the belt speed from the track's own past, the median x-speed over RIDE_GAP of the
    frames that ride the belt (|vy| < 3 cm/s, 0.1 < vx < 0.3, as `conveyor.belt_speed`), both ends at
    or before the anchor, shrunk toward vb0 with BELT_PRIOR frames of weight; 0 on a stopped belt."""
    if not tr.moving:
        return np.zeros(len(tr.anchors))
    j = np.searchsorted(tr.t, tr.t + RIDE_GAP - 1e-6)
    ok = j < len(tr.t)
    i = np.nonzero(ok)[0]
    j = j[ok]
    v = (tr.p[j, :2] - tr.p[i, :2]) / (tr.t[j] - tr.t[i])[:, None]
    ride = (np.abs(v[:, 1]) < 0.03) & (v[:, 0] > 0.1) & (v[:, 0] < 0.3)
    out = np.empty(len(tr.anchors))
    for k, a in enumerate(tr.anchors):
        m = ride & (j <= a)
        n = int(m.sum())
        out[k] = vb0 if n == 0 else (n * float(np.median(v[m, 0])) + BELT_PRIOR * vb0) / (n + BELT_PRIOR)
    return out


def windows(trs: list[C.Track], vb0: float) -> dict[str, torch.Tensor]:
    """Every anchor of every track as one window: the 16-frame history on the 60 Hz grid (the team's
    wrapper), the anchor's state, the rig, the belt estimate and the targets within 3 s."""
    grid = np.arange(-HIST + 1, 1) / 60.0
    cols: dict[str, list] = {k: [] for k in ("hist", "p", "v", "obj", "belt", "r", "rail_w", "rail_h",
                                             "vb", "vb_fixed", "tq", "y", "m1", "m3", "seg")}
    for si, tr in enumerate(trs):
        vs = np.stack([C.ls_slope(tr.t, tr.p, i) for i in range(len(tr.t))])
        q = np.ones(len(tr.t)) if tr.quality is None else tr.quality
        vbe = belt_estimates(tr, vb0)
        for k, a in enumerate(tr.anchors):
            th = tr.t[:a + 1] - tr.t[a]
            h = np.zeros((HIST, HIST_DIM), np.float32)
            for d in range(3):
                h[:, d] = np.interp(grid, th, tr.p[:a + 1, d]) - tr.p[a, d]
                h[:, 3 + d] = np.interp(grid, th, vs[:a + 1, d])
            h[:, 6] = np.interp(grid, th, q[:a + 1])
            h[-1, :3], h[-1, 3:6] = 0.0, vs[a]
            dt = tr.t - tr.t[a]
            sel = (dt > 1e-9) & (dt <= C.HORIZONS[-1] + 1e-9)
            tq, y = dt[sel], tr.p[sel]
            m1, m3 = tq <= 1.0 + 1e-9, np.ones(len(tq), bool)
            ok1 = m1.any() and tq[m1][-1] >= 0.8
            ok3 = tq[-1] >= 0.8 * 3.0 if len(tq) else False
            cols["hist"].append(h)
            cols["p"].append(tr.p[a])
            cols["v"].append(vs[a])
            cols["obj"].append(int(getattr(tr.take, "obj_code", 1)))
            cols["belt"].append(float(tr.moving))
            cols["r"].append(tr.radius)
            cols["rail_w"].append(tr.take.rail_w)
            cols["rail_h"].append(max(tr.take.rail_h, 0.03))
            cols["vb"].append(vbe[k])
            cols["vb_fixed"].append(vb0 if tr.moving else 0.0)
            cols["tq"].append(tq)
            cols["y"].append(y)
            cols["m1"].append(m1 & ok1)
            cols["m3"].append(m3 & ok3)
            cols["seg"].append(si)
    n_max = max(len(t) for t in cols["tq"])
    out = {}
    for k in ("tq", "y", "m1", "m3"):
        shape = (len(cols[k]), n_max) + ((3,) if k == "y" else ())
        a = np.zeros(shape, np.float32 if k in ("tq", "y") else bool)
        for i, x in enumerate(cols[k]):
            a[i, :len(x)] = x
        out[k] = torch.from_numpy(a)
    for k in ("hist", "p", "v"):
        out[k] = torch.from_numpy(np.stack(cols[k]).astype(np.float32))
    for k in ("belt", "r", "rail_w", "rail_h", "vb", "vb_fixed"):
        out[k] = torch.tensor(cols[k], dtype=torch.float32)
    out["obj"] = torch.tensor(cols["obj"], dtype=torch.long)
    out["seg"] = torch.tensor(cols["seg"], dtype=torch.long)
    return out


def take(w: dict, idx) -> dict:
    return {k: v[idx] for k, v in w.items()}


# ---------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------
def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class V5(nn.Module):
    """Physics (per object: mu, crr, e, rail offset) plus a bounded residual acceleration."""

    def __init__(self, phys: dict[int, dict], hidden: int = 128, fixed_belt: bool = False,
                 residual: bool = True, start_corr: bool = False):
        super().__init__()
        self.fixed_belt, self.residual, self.hidden = fixed_belt, residual, hidden
        self.start_corr = start_corr
        self.phys0 = {int(k): dict(v) for k, v in phys.items()}
        P = [self.phys0[k] for k in range(N_OBJ)]
        self.mu_raw = nn.Parameter(torch.tensor([_inv_softplus(p["mu"]) for p in P]))
        self.crr_log = nn.Parameter(torch.tensor([math.log(p["crr"]) for p in P]))
        self.e_raw = nn.Parameter(torch.tensor([math.log(p["e"] / (1 - p["e"])) for p in P]))
        self.rail = nn.Parameter(torch.tensor([p["rail"] for p in P]))
        ctx_in = HIST * HIST_DIM + N_OBJ + 3            # history, object, belt flag, 10 r, belt speed
        self.enc = nn.Sequential(nn.Linear(ctx_in, 2 * hidden), nn.SiLU(), nn.Linear(2 * hidden, hidden),
                                 nn.SiLU())
        self.res = nn.Sequential(nn.Linear(hidden + 8, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        if start_corr:          # the anchor's state corrected from the history: +-1 cm, +-0.3 m/s
            self.start = nn.Linear(hidden, 6)
            nn.init.zeros_(self.start.weight)
            nn.init.zeros_(self.start.bias)

    def physics(self, obj):
        return (F.softplus(self.mu_raw)[obj], torch.exp(self.crr_log)[obj], torch.sigmoid(self.e_raw)[obj],
                self.rail[obj])

    def forward(self, w: dict, steps: int = C.STEPS) -> torch.Tensor:
        """-> (B, steps, 3) positions on the 60 Hz grid after the anchor."""
        obj, r = w["obj"], w["r"]
        B = len(r)
        mu, crr, e, rail = self.physics(obj)
        u = w["vb_fixed"] if self.fixed_belt else w["vb"]
        rw = w["rail_w"] + rail
        rh = w["rail_h"]
        # the start: as RigPhysics (on the belt: at its radius, no vertical speed; inside the rails),
        # the path shifted back by that snap so it starts at the observation
        p_obs, v = w["p"], w["v"].clone()
        ctx = None
        if self.residual:
            ctx = self.enc(torch.cat([w["hist"].flatten(1), F.one_hot(obj, N_OBJ).float(), w["belt"][:, None],
                                      10 * r[:, None], (u / 0.2)[:, None]], -1))
        if self.start_corr:
            d = torch.tanh(self.start(ctx))
            p_obs, v = p_obs + 0.01 * d[:, :3], v + 0.3 * d[:, 3:]
        on = (p_obs[:, 2] - r) < C.SUPPORTED
        lim = rw - r
        p = torch.stack([p_obs[:, 0], torch.maximum(torch.minimum(p_obs[:, 1], lim), -lim),
                         torch.where(on, r, p_obs[:, 2])], -1)
        snap = p_obs - p
        v = torch.stack([v[:, 0], v[:, 1], torch.where(on, torch.zeros_like(r), v[:, 2])], -1)
        wx = torch.where(on, -v[:, 1] / r, torch.zeros_like(r))
        wy = torch.where(on, (v[:, 0] - u) / r, torch.zeros_like(r))
        p_start = p
        dts = sim.DT / SUBSTEPS
        out = []
        for k in range(steps):
            if self.residual:
                t = torch.full((B, 1), (k + 1) * sim.DT)
                a = ACCEL_MAX * torch.tanh(self.res(torch.cat(
                    [ctx, (p - p_start) / 0.3, v, 10 * (p[:, 2:3] - r[:, None]), t], -1)))
            for _ in range(SUBSTEPS):
                p, v, wx, wy = self._substep(p, v, wx, wy, a if self.residual else None, r, u, mu, crr, e,
                                             rw, rh, dts)
            out.append(p)
        return torch.stack(out, 1) + snap[:, None]

    @staticmethod
    def _substep(p, v, wx, wy, a, r, u, mu, crr, e, rw, rh, dts):
        y_before = p[:, 1]
        acc_z = -G + (a[:, 2] if a is not None else 0.0)
        vx = v[:, 0] + (a[:, 0] * dts if a is not None else 0.0)
        vy = v[:, 1] + (a[:, 1] * dts if a is not None else 0.0)
        vz = v[:, 2] + acc_z * dts
        px, py, pz = p[:, 0] + vx * dts, p[:, 1] + vy * dts, p[:, 2] + vz * dts
        c = (pz - r) <= 0
        pz = torch.where(c, r, pz)
        vz = torch.where(c & (vz < 0), -e * vz, vz)
        vz = torch.where(c & (vz < sim.REST_VZ), torch.zeros_like(vz), vz)
        # sphere friction at the contact point toward the belt (sim._contact_rotation)
        sx, sy = vx - r * wy - u, vy + r * wx
        sm = torch.sqrt(sx * sx + sy * sy + 1e-12)
        cap = mu * G * dts
        dv = torch.minimum(sm / 3.5, cap)
        kk = dv / sm
        dvx, dvy = -sx * kk, -sy * kk
        vx2, vy2 = vx + dvx, vy + dvy
        wx2, wy2 = wx + 2.5 / r * dvy, wy - 2.5 / r * dvx
        rolling = c & (sm / 3.5 <= cap)
        rx, ry = vx2 - u, vy2
        rs = torch.sqrt(rx * rx + ry * ry + 1e-12)
        kr = torch.minimum(rs, crr * G * dts) / rs
        vx3, vy3 = vx2 - rx * kr, vy2 - ry * kr
        vx = torch.where(c, torch.where(rolling, vx3, vx2), vx)
        vy = torch.where(c, torch.where(rolling, vy3, vy2), vy)
        wx = torch.where(c, torch.where(rolling, -vy3 / r, wx2), wx)
        wy = torch.where(c, torch.where(rolling, (vx3 - u) / r, wy2), wy)
        # the rails (sim._rails, a sphere)
        live = ((pz - r) < rh) & (y_before.abs() < rw)
        for sgn in (1.0, -1.0):
            hit = live & (sgn * py + r > rw) & (sgn * vy > 0)
            py = torch.where(hit, sgn * (rw - r), py)
            vy = torch.where(hit, -e * vy, vy)
        return torch.stack([px, py, pz], -1), torch.stack([vx, vy, vz], -1), wx, wy

    def config(self) -> dict:
        return {"phys0": self.phys0, "hidden": self.hidden, "fixed_belt": self.fixed_belt,
                "residual": self.residual, "start_corr": self.start_corr}


def ade(fc: torch.Tensor, w: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per window ADE (m) at 1 s and 3 s, the benchmark's way (the forecast interpolated linearly at
    the observation times, the anchor's observation at t = 0); NaN where the horizon is not scored."""
    B = fc.shape[0]
    path = torch.cat([w["p"][:, None], fc], 1)                       # t = 0, 1/60, ...
    x = w["tq"] * sim.FPS
    i0 = x.floor().long().clamp(0, path.shape[1] - 2)
    f = (x - i0).clamp(0, 1)[..., None]
    b = torch.arange(B)[:, None]
    pred = path[b, i0] * (1 - f) + path[b, i0 + 1] * f
    e = torch.sqrt(((pred - w["y"]) ** 2).sum(-1) + 1e-12)
    out = []
    for m in (w["m1"], w["m3"]):
        n = m.sum(1)
        out.append(torch.where(n > 0, (e * m).sum(1) / n.clamp(min=1), torch.full_like(n, float("nan"),
                                                                                         dtype=e.dtype)))
    return out[0], out[1]


def loss_fn(fc: torch.Tensor, w: dict, horizons: str = "both") -> torch.Tensor:
    """0.5 (ADE 1 s + ADE 3 s) per window where both are scored, else what is ("1s": ADE 1 s only,
    the team's loss)."""
    a1, a3 = ade(fc, w)
    if horizons == "1s":
        return torch.nanmean(a1)
    both = torch.stack([a1, a3], 1)
    return torch.nanmean(both, 1).nanmean()


# ---------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------
def release_tracks(split: str, vb0: float | None = None):
    takes = [t for o in ("balls", "eggs") for t in C.load_release(o, split)]
    if vb0 is None:
        vb0 = C.belt_speed(takes)
    return C.tracks(takes, 0.0, vb0), vb0


def fitted_physics(train: list[C.Track]) -> dict[int, dict]:
    """fit_rig per object on the training split (observed start); the two balls share theirs."""
    out = {}
    balls = [t for t in train if t.take.obj == "balls"]
    eggs = [t for t in train if t.take.obj == "eggs"]
    pb, _ = C.fit_rig(balls, observed_start=True)
    pe, _ = C.fit_rig(eggs, observed_start=True) if eggs else (pb, None)
    for code in range(N_OBJ):
        out[code] = dict(pe if code == 2 else pb)
    return out


def train(seed: int, fixed_belt: bool = False, epochs: int = 60, patience: int = 12, lr: float = 1e-3,
          batch: int = 128, tag: str | None = None, threads: int = 4, hidden: int = 128,
          horizons: str = "both", start_corr: bool = False, source: str = "release",
          init: str | None = None) -> dict:
    """source "release": the team's Sept 2 release (train / validation splits); "ours": our balls'
    training day (22 Sep) and validation day (16 Sep). init: a trained v5 to start from (its
    configuration replaces the arguments)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    tag = tag or f"v5{'_fixedbelt' if fixed_belt else ''}_s{seed}"
    path = C.OUT / "models" / f"{tag}.pt"
    if source == "ours":
        tk = C.load("balls", "train")
        dz, vb0 = C.rest_height(tk), C.belt_speed(tk)
        tr_tracks, va_tracks = C.tracks(tk, dz, vb0), C.tracks(C.load("balls", "val"), dz, vb0)
    else:
        tr_tracks, vb0 = release_tracks("train")
        va_tracks, _ = release_tracks("val", vb0)
    phys_file = C.OUT / "models" / f"v5_physics0{'_ours' if source == 'ours' else ''}.json"
    if phys_file.exists():
        phys = {int(k): v for k, v in json.loads(phys_file.read_text()).items()}
    else:
        phys = fitted_physics(tr_tracks)
        phys_file.write_text(json.dumps(phys, indent=1))
    print(f"[{tag}] fitted physics (start): {phys}; belt {vb0:.3f} m/s", flush=True)
    W, V = windows(tr_tracks, vb0), windows(va_tracks, vb0)
    n = len(W["r"])
    print(f"[{tag}] {n} training windows, {len(V['r'])} validation windows", flush=True)
    model = V5(phys, hidden, fixed_belt=fixed_belt, start_corr=start_corr) if init is None else \
        load(C.OUT / "models" / f"{init}.pt").train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / 10)

    def validate():
        model.eval()
        a1s, a3s = [], []
        with torch.no_grad():
            for i in range(0, len(V["r"]), 512):
                wv = take(V, slice(i, i + 512))
                a1, a3 = ade(model(wv), wv)
                a1s.append(a1)
                a3s.append(a3)
        model.train()
        a1, a3 = torch.cat(a1s), torch.cat(a3s)
        return float(torch.nanmean(a1)) * 100, float(torch.nanmean(a3)) * 100

    v1, v3 = validate()
    best, stale, curve = 0.5 * (v1 + v3), 0, [{"epoch": -1, "val_ade1": v1, "val_ade3": v3}]
    print(f"[{tag}] physics only: validation {v1:.2f} / {v3:.2f} cm", flush=True)
    torch.save({"state": model.state_dict(), "config": model.config(), "epoch": -1}, path)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, batch):
            wb = take(W, perm[i:i + batch])
            loss = loss_fn(model(wb), wb, horizons)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        v1, v3 = validate()
        score = 0.5 * (v1 + v3)
        mu, crr, e, rail = (x.detach().numpy().round(4).tolist() for x in model.physics(torch.arange(N_OBJ)))
        curve.append({"epoch": ep, "train": float(np.mean(losses)) * 100, "val_ade1": v1, "val_ade3": v3,
                      "mu": mu, "crr": crr, "e": e, "rail": rail})
        print(f"[{tag}] epoch {ep:2d} train {np.mean(losses) * 100:.2f} validation {v1:.2f} / {v3:.2f} cm "
              f"mu {mu} crr {crr} e {e} rail {rail} ({time.time() - t0:.0f} s)", flush=True)
        if score < best - 1e-4:
            best, stale = score, 0
            torch.save({"state": model.state_dict(), "config": model.config(), "epoch": ep}, path)
        else:
            stale += 1
            if stale >= patience:
                break
    info = {"tag": tag, "best_val": best, "curve": curve, "belt_train": vb0}
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(f"[{tag}] kept validation {best:.2f} cm", flush=True)
    return info


def load(path) -> V5:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    m = V5({int(k): v for k, v in cfg["phys0"].items()}, cfg["hidden"], cfg["fixed_belt"], cfg["residual"],
           cfg.get("start_corr", False))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


class V5Predictor:
    """A trained v5 as a conveyor benchmark predictor; vb0 the training split's belt speed."""

    def __init__(self, path, vb0: float, name: str):
        self.model, self.vb0, self.name = load(path), vb0, name

    def forecast(self, tr: C.Track) -> np.ndarray:
        w = windows([tr], self.vb0)
        with torch.no_grad():
            return self.model(w).numpy().astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--fixed-belt", action="store_true")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--loss", default="both", choices=("both", "1s"))
    t.add_argument("--tag")
    t.add_argument("--start-corr", action="store_true")
    t.add_argument("--source", default="release", choices=("release", "ours"))
    t.add_argument("--init")
    t.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.seed, a.fixed_belt, a.epochs, tag=a.tag, threads=a.threads, hidden=a.hidden, horizons=a.loss,
              start_corr=a.start_corr, source=a.source, init=a.init, lr=a.lr)


if __name__ == "__main__":
    main()
