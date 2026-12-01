"""v4wide_start: v4wide anchored with a learned correction of the state its forecast starts from
(docs/design.md, "v4wide with a learned start").

The loop's forces stay v4wide's (frozen). At each anchor a small head reads the loop's state (the
model's memory, the filter's velocity and uncertainty, its last 16 frames of history) and shifts the
start position by up to +-1 cm and the velocity by up to +-0.3 m/s; the loop then rolls 3 s ahead as
the benchmark runs it. The head is trained end to end through that rollout on the release's training
split, loss 0.5 (ADE 1 s + ADE 3 s) per window, the best epoch on the release's validation split.

v4wide_e2e / v4_e2e (docs/design.md, "v4wide fine-tuned end to end"): no head; every weight of v4wide
anchored (the release) or v4 anchored (our rig) trained on the same loss through the same rollout, the
anchor states rebuilt with the current weights every epoch.

    python -m lrn.start train --seed 0        # head on v4wide_anchored_s0 -> out/models/v4wide_start_s0.pt
    python -m lrn.start e2e --seed 0 [--source ours]   # -> out/models/v4wide_e2e_s0.pt (v4_e2e_s0.pt)
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn

from . import conveyor as C

HIST = 16                  # frames of the filter's history the head reads
P_MAX, V_MAX = 0.01, 0.3   # the largest shift of the start position (m) and velocity (m/s)
STATE = ("p", "v", "P00", "P01", "P11", "hist", "h", "last_action")


class StartHead(nn.Module):
    """The loop's state at the anchor -> a bounded shift of its position and velocity. Its last layer
    is zero at the start, so it starts as no correction."""

    def __init__(self, latent: int = 64, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent + 3 * HIST + 9, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def features(s: dict) -> torch.Tensor:
        rel = (s["hist"][:, -HIST:] - s["p"][:, None]).flatten(1) * 20.0      # cm-scale offsets
        return torch.cat([s["h"], rel, s["v"] * 5.0, s["P00"].sqrt() * 100.0, s["P11"].sqrt() * 10.0], 1)

    def forward(self, s: dict) -> tuple[torch.Tensor, torch.Tensor]:
        o = self.net(self.features(s))
        return s["p"] + P_MAX * torch.tanh(o[:, :3]), s["v"] + V_MAX * torch.tanh(o[:, 3:])


# ---------------------------------------------------------------------------------------------------
# Windows: the loop's state at every anchor and the benchmark's targets
# ---------------------------------------------------------------------------------------------------
def windows(loop: C.Loop, trs: list[C.Track]) -> dict:
    """Every anchor of every track: the loop's state there (no gradients; the base model is frozen),
    its scene, the anchor's observation and the observations within 3 s, with the benchmark's masks
    for ADE at 1 s and 3 s (an observation within [0.8 H, H])."""
    cols: dict[str, list] = {k: [] for k in STATE + ("scene", "p_obs", "tq", "y", "m1", "m3", "seg")}
    for si, tr in enumerate(trs):
        c = loop.anchor_states(tr)
        for k in STATE:
            if hasattr(c, k):
                cols[k].append(getattr(c, k))
        cols["scene"].append(c.scene)
        for a in tr.anchors:
            dt = tr.t - tr.t[a]
            sel = (dt > 1e-9) & (dt <= C.HORIZONS[-1] + 1e-9)
            tq, y = dt[sel], tr.p[sel]
            m1 = tq <= 1.0 + 1e-9
            ok1 = bool(m1.any()) and tq[m1][-1] >= 0.8
            ok3 = bool(len(tq)) and tq[-1] >= 0.8 * 3.0
            cols["p_obs"].append(tr.p[a])
            cols["tq"].append(tq)
            cols["y"].append(y)
            cols["m1"].append(m1 & ok1)
            cols["m3"].append(np.ones(len(tq), bool) & ok3)
            cols["seg"].append(si)
    w = {k: torch.cat(cols[k]) for k in STATE + ("scene",) if cols[k]}
    n_max = max(len(t) for t in cols["tq"])
    for k in ("tq", "y", "m1", "m3"):
        shape = (len(cols[k]), n_max) + ((3,) if k == "y" else ())
        a = np.zeros(shape, np.float32 if k in ("tq", "y") else bool)
        for i, x in enumerate(cols[k]):
            a[i, :len(x)] = x
        w[k] = torch.from_numpy(a)
    w["p_obs"] = torch.from_numpy(np.stack(cols["p_obs"]).astype(np.float32))
    w["seg"] = torch.tensor(cols["seg"])
    return w


def take(w: dict, idx) -> dict:
    return {k: v[idx] for k, v in w.items()}


def tracker(template, s: dict):
    """A Tracker over a batch of anchor states (the base loop's settings, these states)."""
    from .loop import Tracker
    c = Tracker.__new__(Tracker)
    c.__dict__.update(template.__dict__)
    for k in STATE:
        if k in s:
            setattr(c, k, s[k])
    c.scene = s["scene"]
    if getattr(c, "r_support", None) is not None:
        c.r_support = c.r_support[:1].expand(len(s["p"]))
    return c


def ade(fc: torch.Tensor, w: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Per window ADE (m) at 1 s and 3 s, the benchmark's way (the forecast interpolated linearly at the
    observation times, the anchor's observation at t = 0); NaN where the horizon is not scored."""
    path = torch.cat([w["p_obs"][:, None], fc], 1)
    x = w["tq"] * 60.0
    i0 = x.floor().long().clamp(0, path.shape[1] - 2)
    f = (x - i0).clamp(0, 1)[..., None]
    b = torch.arange(len(fc))[:, None]
    pred = path[b, i0] * (1 - f) + path[b, i0 + 1] * f
    e = torch.sqrt(((pred - w["y"]) ** 2).sum(-1) + 1e-12)
    out = []
    for m in (w["m1"], w["m3"]):
        n = m.sum(1)
        nan = torch.full_like(e[:, 0], float("nan"))
        out.append(torch.where(n > 0, (e * m).sum(1) / n.clamp(min=1), nan))
    return out[0], out[1]


def loss_fn(fc: torch.Tensor, w: dict) -> torch.Tensor:
    a1, a3 = ade(fc, w)
    return torch.nanmean(torch.stack([a1, a3], 1), 1).nanmean()


def forecast(head: StartHead | None, template, w: dict) -> torch.Tensor:
    s = dict(w)
    if head is not None:
        s["p"], s["v"] = head(w)
    return C.Loop.rollout(tracker(template, s))


# ---------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------
def base_loop(seed: int, train: list[C.Track], base: str = "v4wide_anchored",
              trainable: bool = False) -> tuple[C.Loop, dict]:
    """v4wide anchored (or v4 anchored), its noise chosen on the training split as the benchmark
    chooses it; frozen unless trainable."""
    from .model import load
    from .tracklets import Q_SCALE_GRID
    net = load(C.OUT / "models" / f"{base}_s{seed}.pt", torch.device("cpu")).eval()
    for p in net.parameters():
        p.requires_grad_(trainable)
    phys = C.rig_fit(train)
    with torch.no_grad():
        lp, scores = C.tuned_loop(net, f"{base}_s{seed}", "q_scale", Q_SCALE_GRID, train, 1.0, phys)
    return lp, {"q_scale": float(lp.noise.split()[1]), "phys": phys, "q_scores": scores}


def release_tracks(split: str, source: str = "release") -> tuple[list[C.Track], list[C.Track]]:
    """Balls: the training split's tracks and those of `split`, built as the benchmark builds them."""
    ld = C.load_release if source == "release" else C.load
    tr_takes = ld("balls", "train")
    dz = 0.0 if source == "release" else C.rest_height(tr_takes)
    vb = C.belt_speed(tr_takes)
    return C.tracks(tr_takes, dz, vb), C.tracks(ld("balls", split), dz, vb)


def evaluate(head, template, w: dict, batch: int = 256) -> tuple[float, float, float]:
    a1s, a3s = [], []
    with torch.no_grad():
        for i in range(0, len(w["p"]), batch):
            sub = take(w, slice(i, i + batch))
            a1, a3 = ade(forecast(head, template, sub), sub)
            a1s.append(a1)
            a3s.append(a3)
    a1, a3 = torch.cat(a1s), torch.cat(a3s)
    m1, m3 = float(a1.nanmean()) * 100, float(a3.nanmean()) * 100
    return 0.5 * (m1 + m3), m1, m3


def train(seed: int, epochs: int = 60, patience: int = 12, lr: float = 1e-3, batch: int = 128,
          threads: int = 4, tag: str | None = None) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    tag = tag or f"v4wide_start_s{seed}"
    t0 = time.time()
    train_trs, val_trs = release_tracks("val")
    loop, info = base_loop(seed, train_trs)
    wt, wv = windows(loop, train_trs), windows(loop, val_trs)
    template = loop.anchor_states(train_trs[0])
    print(f"[{tag}] q_scale {info['q_scale']:g}; {len(wt['p'])} training windows, {len(wv['p'])} "
          f"validation ({time.time() - t0:.0f} s)", flush=True)
    head = StartHead(latent=wt["h"].shape[1])
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    steps = epochs * math.ceil(len(wt["p"]) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    v0 = evaluate(None, template, wv)
    curve = [{"epoch": -1, "val": v0[0], "val_ade1": v0[1], "val_ade3": v0[2]}]
    print(f"[{tag}] no correction: validation {v0[1]:.2f} / {v0[2]:.2f} cm", flush=True)
    best, best_state, since = v0[0], None, 0
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(wt["p"]), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), batch):
            sub = take(wt, perm[i:i + batch])
            loss = loss_fn(forecast(head, template, sub), sub)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(sub["p"])
        head.eval()
        v = evaluate(head, template, wv)
        curve.append({"epoch": ep, "train": tot / len(perm) * 100, "val": v[0], "val_ade1": v[1],
                      "val_ade3": v[2]})
        print(f"[{tag}] epoch {ep} train {tot / len(perm) * 100:.2f} validation {v[1]:.2f} / {v[2]:.2f} cm "
              f"({time.time() - t0:.0f} s)", flush=True)
        if v[0] < best:
            best, since = v[0], 0
            best_state = {k: x.clone() for k, x in head.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    path = C.OUT / "models" / f"{tag}.pt"
    torch.save({"head": head.state_dict(), "latent": wt["h"].shape[1], "base": f"v4wide_anchored_s{seed}",
                "q_scale": info["q_scale"]}, path)
    meta = {"tag": tag, "base": f"v4wide_anchored_s{seed}", "q_scale": info["q_scale"], "phys": info["phys"],
            "best_val": best, "curve": curve, "seconds": time.time() - t0}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"[{tag}] kept validation {best:.2f} cm", flush=True)
    return meta


def train_e2e(seed: int, source: str = "release", epochs: int = 60, patience: int = 12, lr: float = 1e-4,
              batch: int = 128, threads: int = 4, tag: str | None = None) -> dict:
    """Every weight of the anchored model trained through the 3 s rollout (no start head)."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    base = "v4wide_anchored" if source == "release" else "v4_anchored"
    tag = tag or f"{'v4wide' if source == 'release' else 'v4'}_e2e_s{seed}"
    t0 = time.time()
    train_trs, val_trs = release_tracks("val", source)
    loop, info = base_loop(seed, train_trs, base, trainable=True)
    net = loop.pred
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n_win = sum(len(tr.anchors) for tr in train_trs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(n_win / batch))

    def states():
        net.eval()
        return windows(loop, train_trs), windows(loop, val_trs), loop.anchor_states(train_trs[0])

    wt, wv, template = states()
    v0 = evaluate(None, template, wv)
    curve = [{"epoch": -1, "val": v0[0], "val_ade1": v0[1], "val_ade3": v0[2]}]
    print(f"[{tag}] {base}_s{seed}, q_scale {info['q_scale']:g}; {len(wt['p'])} training windows, "
          f"{len(wv['p'])} validation; start: validation {v0[1]:.2f} / {v0[2]:.2f} cm "
          f"({time.time() - t0:.0f} s)", flush=True)
    best, since = v0[0], 0
    best_state = {k: x.clone() for k, x in net.state_dict().items()}
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        if ep > 0:
            wt, wv, template = states()                 # the anchor states under the current weights
        perm = torch.randperm(len(wt["p"]), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), batch):
            sub = take(wt, perm[i:i + batch])
            loss = loss_fn(forecast(None, template, sub), sub)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(sub["p"])
        _, wv, template = states()
        v = evaluate(None, template, wv)
        curve.append({"epoch": ep, "train": tot / len(perm) * 100, "val": v[0], "val_ade1": v[1],
                      "val_ade3": v[2]})
        print(f"[{tag}] epoch {ep} train {tot / len(perm) * 100:.2f} validation {v[1]:.2f} / {v[2]:.2f} cm "
              f"({time.time() - t0:.0f} s)", flush=True)
        if v[0] < best:
            best, since = v[0], 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    ck = torch.load(C.OUT / "models" / f"{base}_s{seed}.pt", weights_only=True)
    ck["state"] = best_state
    path = C.OUT / "models" / f"{tag}.pt"
    torch.save(ck, path)
    meta = {"tag": tag, "base": f"{base}_s{seed}", "source": source, "q_scale": info["q_scale"],
            "phys": info["phys"], "best_val": best, "curve": curve, "seconds": time.time() - t0}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"[{tag}] kept validation {best:.2f} cm", flush=True)
    return meta


class StartPredictor:
    """v4wide_start as a benchmark predictor: the base loop's state at each anchor, corrected, rolled."""

    def __init__(self, path, train: list[C.Track]):
        from .model import load
        from .tracklets import noise_kw
        ck = torch.load(path, weights_only=True)
        net = load(C.OUT / "models" / f"{ck['base']}.pt", torch.device("cpu")).eval()
        self.loop = C.Loop(net, noise_kw("q_scale", ck["q_scale"]), "", 1.0, C.rig_fit(train))
        self.head = StartHead(latent=ck["latent"])
        self.head.load_state_dict(ck["head"])
        self.head.eval()
        self.name = path.stem if hasattr(path, "stem") else str(path)
        self.noise = f"q_scale {ck['q_scale']:g}"

    def forecast(self, tr: C.Track) -> np.ndarray:
        c = self.loop.anchor_states(tr)
        s = {k: getattr(c, k) for k in STATE if hasattr(c, k)}
        s["scene"] = c.scene
        with torch.no_grad():
            s["p"], s["v"] = self.head(s)
            return C.Loop.rollout(tracker(c, s)).double().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--tag")
    e = sub.add_parser("e2e")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--source", default="release", choices=("release", "ours"))
    e.add_argument("--epochs", type=int, default=60)
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--tag")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.seed, epochs=a.epochs, threads=a.threads, tag=a.tag)
    elif a.cmd == "e2e":
        train_e2e(a.seed, a.source, epochs=a.epochs, threads=a.threads, tag=a.tag)


if __name__ == "__main__":
    main()
