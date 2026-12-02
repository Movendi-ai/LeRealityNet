"""Self-supervised training: the loop learns from its own prediction errors, on observations only.

    python -m lrn.selfsup            # the controlled experiment below

Real takes have no ground truth. A reality model does not need it: every observation is first
predicted, and the prediction is scored when the observation arrives. The training objective of
lrn/train.py, with observations (and their measurement variance R) in place of the truth:
  in the loop    at every frame, the observation z under the filter's predicted distribution
                 N(p', P'_pp + R), then the filter corrects (unobserved frames: persist, no score);
  open loop      from a window of observations, the model's own rollout; the next 0.5 s of
                 observations under N(mean, sigma^2 + R).
An observation sequence is (z, R, seen, scene geometry) on the model's 60 Hz grid: from a
simulation (from_sim) or from a recorded take (from_take; a 30 fps take is every other frame seen).

The experiment: a domain shift that only unlabelled data reveals. v2.1 was trained on belts with
friction 0.2-0.8; the target world has slippery belts (half the scenes down to 0.01, as the first
real take suggested). Fine-tune v2.1 on the target world's observations only (self-supervised) and,
as the reference, on its truth (supervised, lrn/train.py), with the same data and steps; score
both on held-out target trajectories against the truth.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import sim
from .data import EpisodeSet
from .loop import SEG, WARMUP, Tracker
from .model import OUT, load, output_paths
from .predict import SIGMA_OBS, T, rollout

H = 30                      # open-loop horizon, frames (0.5 s)


@dataclass
class Sequences:
    z: torch.Tensor          # (N, F, 3) observations (interpolated between observed frames)
    R: torch.Tensor          # (N, F, 3) their measurement variances
    seen: torch.Tensor       # (N, F) bool
    scene: torch.Tensor      # (N, n_scene) geometry (the hidden physics columns are not used)
    every: int = 1           # observed every n-th frame (windows start on an observed frame)
    group: torch.Tensor | None = None   # (N,) installation of each sequence (E2b's per-installation memory)
    support_r: torch.Tensor | None = None   # (N, F) E6: how far the body reaches below its centre, observed
    orient: torch.Tensor | None = None      # (N, F, 3) E8: an orientation feature, observed

    def __len__(self) -> int:
        return len(self.z)


def from_sim(ep: sim.Episodes, noise: float = SIGMA_OBS, every: int = 1, seed: int = 0) -> Sequences:
    """Noisy observations of simulated trajectories; `every` > 1: a slower sensor (2 = 30 fps)."""
    rng = np.random.default_rng(seed)
    z = ep.pos + rng.normal(0, noise, ep.pos.shape).astype(np.float32)
    seen = np.zeros(ep.pos.shape[:2], bool)
    seen[:, ::every] = True
    z = _fill(z, seen[0])
    o = getattr(ep, "orient", None)                                   # E8: observed exactly
    return Sequences(torch.from_numpy(z), torch.full(z.shape, noise ** 2), torch.from_numpy(seen),
                     torch.from_numpy(ep.scene), every,
                     orient=None if o is None else torch.from_numpy(np.asarray(o, np.float32)))


def _fill(z: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Unobserved frames: linear between the observed frames around them (held after the last).
    The model's history window only ever ends on an observed frame, so no value comes from its future."""
    obs = np.flatnonzero(seen)
    f = np.arange(z.shape[-2])
    out = z.copy()
    for c in range(3):
        out[..., c] = np.stack([np.interp(f, obs, zz[obs, c]) for zz in z.reshape(-1, *z.shape[-2:])]
                               ).reshape(out[..., c].shape)
    return out


def from_take(meas: dict, scene: torch.Tensor, fps: float, source: str = "centroid",
              sigma: float = 0.01) -> Sequences:
    """A measured take (lrn.take.measure) on the model's 60 Hz grid, from its first to its last
    observation. R: the learned variance for learned measurements, sigma^2 for the centroid."""
    sub = max(1, round(sim.FPS / fps))
    idx = np.flatnonzero(meas["seen"])
    frames = np.arange(idx[0], idx[-1] + 1)
    n = len(frames) * sub - (sub - 1)
    z = np.zeros((n, 3), np.float32)
    R = np.full((n, 3), sigma ** 2, np.float32)
    seen = np.zeros(n, bool)
    for j, f in enumerate(frames):
        k = j * sub
        if meas["seen"][f]:
            z[k] = meas[source][f]
            seen[k] = True
            if source != "centroid":
                R[k] = np.maximum(meas["var"][f], SIGMA_OBS ** 2)
    z = _fill(z, seen)
    return Sequences(torch.from_numpy(z)[None], torch.from_numpy(R)[None], torch.from_numpy(seen)[None],
                     scene.reshape(1, -1), sub)


def _gather(x: torch.Tensor, i: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    return x[i[:, None], f] if f.dim() == 2 else x[i, f]


def loop_obs_nll(net, d: Sequences, i: torch.Tensor, t0: torch.Tensor) -> torch.Tensor:
    """In the loop: the observations of SEG frames under the filter's predicted distribution."""
    back = torch.arange(-T + 1, 1)
    ori = getattr(net, "reads_orient", False) and d.orient is not None     # E8

    def o_at(k):
        return d.orient[i, t0 + k] if ori else None
    trk = Tracker(net, _gather(d.z, i, t0[:, None] + back), d.scene[i],
                  orient=_gather(d.orient, i, t0[:, None] + back) if ori else None)
    def orient(k):                       # E6: the lowest point from the last observed orientation
        if d.support_r is not None:
            trk.r_support = d.support_r[i, t0 + k - 1]
    for k in range(1, WARMUP + 1):
        orient(k)
        trk.predict()
        trk.correct(d.z[i, t0 + k], d.seen[i, t0 + k], d.R[i, t0 + k], o=o_at(k))
    loss, count = 0.0, 0.0
    for k in range(WARMUP + 1, WARMUP + 1 + SEG):
        orient(k)
        trk.predict()
        z, R, s = d.z[i, t0 + k], d.R[i, t0 + k], d.seen[i, t0 + k]
        S = trk.P00 + R
        nll = ((z - trk.p) ** 2 / (2 * S) + 0.5 * torch.log(S)).mean(1)
        loss = loss + (nll * s).sum()
        count = count + s.sum()
        trk.correct(z, s, R, o=o_at(k))
    return loss / count.clamp(min=1)


def rollout_obs_nll(net, d: Sequences, i: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Open loop: from T observations up to t, the next H observations under the rollout."""
    back, ahead = torch.arange(-T + 1, 1), torch.arange(1, H + 1)
    r_sup = None if d.support_r is None else d.support_r[i, t]           # E6: held through the rollout
    ori = getattr(net, "reads_orient", False) and d.orient is not None     # E8: over the history
    mean, sig = rollout(net, _gather(d.z, i, t[:, None] + back), d.scene[i], H, r_support=r_sup,
                        orient=_gather(d.orient, i, t[:, None] + back) if ori else None)
    z, R, s = (_gather(x, i, t[:, None] + ahead) for x in (d.z, d.R, d.seen))
    S = sig ** 2 + R
    nll = ((z - mean) ** 2 / (2 * S) + 0.5 * torch.log(S)).mean(-1)
    return (nll * s).sum() / s.sum().clamp(min=1)


def _sampler(d: Sequences, gen: torch.Generator, batch: int):
    """Windows over d that end on an observed frame (an interpolated one would read the next
    observation): -> a function returning (rollout rows, ends, loop rows, loop starts)."""
    F = d.z.shape[1]
    t_lo, t_hi = T - 1 + d.every, F - 1 - H
    l_hi = F - 1 - WARMUP - SEG

    def ok_ends(hi):
        e = [torch.nonzero(d.seen[k, t_lo:hi + 1])[:, 0] + t_lo for k in range(len(d))]
        n = torch.tensor([max(len(x), 1) for x in e])
        out = torch.full((len(d), int(n.max())), t_lo, dtype=torch.long)
        for k, x in enumerate(e):
            out[k, :len(x)] = x
        return out, n
    ends, n_end = ok_ends(t_hi)
    lends, n_lend = ok_ends(l_hi)

    def draw():
        i = torch.randint(0, len(d), (batch,), generator=gen)
        li = torch.randint(0, len(d), (batch // 4,), generator=gen)
        t = ends[i, torch.randint(0, 1 << 30, (batch,), generator=gen) % n_end[i]]
        lt = lends[li, torch.randint(0, 1 << 30, (batch // 4,), generator=gen) % n_lend[li]]
        return i, t, li, lt
    return draw


# E2c: mid-range physical parameters, normalised as latent.physics_inputs (g 13, belt 0.4 m/s, mu 0.5,
# e 0.4, crr 0.01)
PHYS_DEFAULT = torch.tensor([[1.3, 0.8, 1.0, 0.8, 0.2]])
# E5: the restitution's starting logit (0.3)
E_LOGIT_DEFAULT = float(torch.logit(torch.tensor(0.3)))


def snapshot(net) -> dict:
    """The model's state for early stopping, with the E2b / E2c per-installation tables."""
    out = {k: v.clone() for k, v in net.state_dict().items()}
    for t in ("h0_table", "phys_table", "e_table"):
        if getattr(net, t, None) is not None:
            out["__" + t] = getattr(net, t).detach().clone()
    return out


def fine_tune(init: str, d: Sequences, steps: int = 3000, batch: int = 256, lr: float = 5e-4,
              seed: int = 0, tag: str = "selfsup", validate=None, every: int = 250,
              mix: Sequences | None = None, mix_weight: float = 1.0, motion_only: bool = False,
              mode: str = "all", anchor_l2: float = 0.0, phys_init: torch.Tensor | None = None,
              phys_fixed: tuple = ()) -> tuple:
    """Fine-tune a process model on observation sequences (no truth). -> (model, checkpoint path).
    validate: a function of the model -> a score (lower is better), evaluated before training and
    every `every` steps; the best state is kept (early stopping), the untouched model included.
    mix: other sequences (e.g. simulated) trained on at the same time, weighted by mix_weight
    (co-training: small real data does not make the model forget its physics).
    motion_only: train only the output rows that give the acceleration (a LatentNet's head); the
    memory, the hidden layers and the sigma rows stay frozen, so the model can change where it
    predicts an object goes but not how sure it is.
    mode (E2): "all" (every weight), "motion" (as motion_only) or "bias" (only the output layer's six
    biases: a constant offset on the acceleration and its log sigma). anchor_l2 > 0 adds
    anchor_l2 * sum((w - w_start)^2) over the trained weights (an L2 anchor to the starting model).
    mode "h0" (E2b): every weight frozen; one starting memory per installation (d.group) is trained.
    mode "phys" (E2c, a physics-given model): every weight frozen; the physical parameters of each
    installation are identified (from phys_init, default mid-range values).
    mode "contact" (E5, a hybrid model): every weight frozen; the contact parameters of each
    installation (latent.LatentNet.e_table: rail and support restitution, rail and support offsets)
    are identified (from phys_init, default restitution 0.3 and no offsets)."""
    if motion_only:
        mode = "motion"
    torch.manual_seed(seed)
    net = load(init, torch.device("cpu")).train()
    ck = torch.load(init, map_location="cpu", weights_only=True)
    params = list(net.parameters())
    if mode in ("motion", "bias"):
        last = net.head[-1]
        for p_ in net.parameters():
            p_.requires_grad_(False)
        params = [last.weight, last.bias] if mode == "motion" else [last.bias]
        for p_ in params:
            p_.requires_grad_(True)
            if mode == "motion":
                p_.register_hook(lambda g: torch.cat([g[:3], torch.zeros_like(g[3:])]))   # rows 3: sigma
    table = {"h0": "h0_table", "phys": "phys_table", "contact": "e_table"}.get(mode)
    if table:                                  # E2b / E2c: only a per-installation table is trained
        for p_ in net.parameters():
            p_.requires_grad_(False)
        n = int(d.group.max()) + 1
        start_table = (torch.zeros(n, net.latent) if mode == "h0"
                       else torch.tensor([[E_LOGIT_DEFAULT, E_LOGIT_DEFAULT, 0.0, 0.0]]).expand(n, -1).clone()
                       if mode == "contact" and phys_init is None
                       else PHYS_DEFAULT.expand(n, -1).clone() if phys_init is None else phys_init.clone())
        # a plain attribute, not a registered parameter: kept out of the state dict on purpose
        object.__setattr__(net, table, torch.nn.Parameter(start_table))
        params = [getattr(net, table)]
        if phys_fixed:                          # parameters known a priori (e.g. gravity) stay fixed
            keep = torch.ones(start_table.shape[1])
            keep[list(phys_fixed)] = 0.0
            params[0].register_hook(lambda g: g * keep)
    start = [p_.detach().clone() for p_ in params] if anchor_l2 > 0 else None
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0 if mode != "all" or anchor_l2 > 0 else 1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    gen = torch.Generator().manual_seed(seed)
    draw = _sampler(d, gen, batch)
    draw_mix = _sampler(mix, gen, batch) if mix is not None else None
    t1 = time.time()
    best = (float("inf"), 0, None)
    if validate is not None:
        net.eval()
        with torch.no_grad():
            best = (validate(net), 0, snapshot(net))
        net.train()
        print(f"[{tag}] step     0 validation {best[0]:.2f}", flush=True)
    for step in range(1, steps + 1):
        i, t, li, lt = draw()
        if table:
            setattr(net, table.replace("table", "group"), d.group[i])
            loss = rollout_obs_nll(net, d, i, t)
            setattr(net, table.replace("table", "group"), d.group[li])
            loss = loss + loop_obs_nll(net, d, li, lt)
        else:
            loss = rollout_obs_nll(net, d, i, t) + loop_obs_nll(net, d, li, lt)
        if draw_mix is not None:
            i, t, li, lt = draw_mix()
            hybrid = getattr(net, "e_table", None) is not None    # E5: simulated rows use the scene's truth
            if hybrid:
                net.e_group = torch.full((len(i),), -1, dtype=torch.long)
            m = rollout_obs_nll(net, mix, i, t)
            if hybrid:
                net.e_group = torch.full((len(li),), -1, dtype=torch.long)
            loss = loss + mix_weight * (m + loop_obs_nll(net, mix, li, lt))
            if hybrid:
                net.e_group = None
        if start is not None:
            loss = loss + anchor_l2 * sum(((p_ - s_) ** 2).sum()
                                          for p_, s_ in zip(params, start, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            print(f"[{tag}] step {step:5d} loss {loss.item():8.3f} ({time.time() - t1:.0f} s)", flush=True)
        if validate is not None and (step % every == 0 or step == steps):
            net.eval()
            with torch.no_grad():
                score = validate(net)
            net.train()
            print(f"[{tag}] step {step:5d} validation {score:.2f}", flush=True)
            if score < best[0]:
                best = (score, step, snapshot(net))
    if validate is not None:
        print(f"[{tag}] kept step {best[1]} (validation {best[0]:.2f})", flush=True)
        net.load_state_dict({k: v for k, v in best[2].items() if not k.startswith("__")})
        for t in ("h0_table", "phys_table", "e_table"):
            if "__" + t in best[2]:
                object.__setattr__(net, t, best[2]["__" + t])
    path = OUT / "models" / f"{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {table: getattr(net, table).detach().clone()} if table else {}
    torch.save({**{k: v for k, v in ck.items() if k != "state"}, "state": net.state_dict(), **extra}, path)
    return net.eval(), path


def results_md(rep: dict) -> str:
    every = rep["every"]
    L = ["# Self-supervised fine-tuning: observations only vs truth", "",
         f"Generated by `python -m lrn.selfsup`. Target world: belts with friction down to {rep['mu_min']} "
         f"(half the scenes slippery); {rep['n_train']} training trajectories (sim seed 0) observed "
         f"{'every frame' if every == 1 else f'every {every} frames'} with 1.3 mm noise; "
         f"{rep['steps']} steps from `{rep['init']}`; test {rep['n_test']} target trajectories (seed 2), "
         "50,000 windows.",
         "", "| model | h = 8 p50 (mm) | h = 30 p50 (mm) | h = 30 p50, slippery scenes "
         "| h = 30 p90, slippery |",
         "|---|---|---|---|---|"]
    for r in rep["rows"]:
        L.append(f"| {r['model']} | {r['h8_p50_mm']:.2f} | {r['h30_p50_mm']:.2f} | "
                 f"{r['h30_p50_mm_slippery']:.2f} | {r['h30_p90_mm_slippery']:.1f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    from .gate import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/v2.1/learned_s0.pt")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--mu-min", type=float, default=0.01)
    ap.add_argument("--every", type=int, default=2, help="observe every n-th frame (2: a 30 fps sensor)")
    ap.add_argument("--seed", type=int, default=0, help="fine-tuning seed (the data stay the same)")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    from .train import train as supervised
    sfx = "" if a.seed == 0 else f"_s{a.seed}"
    t0 = time.time()
    ep_tr = sim.simulate(a.n_train, seed=0, mu_range=(a.mu_min, 0.8))
    d = from_sim(ep_tr, every=a.every, seed=0)
    _, ss_path = fine_tune(a.init, d, steps=a.steps, seed=a.seed, tag=f"selfsup_slip{sfx}")
    # the reference: the same trajectories with their truth (lrn/train.py's objective, same steps)
    rep_sup = supervised(seed=a.seed, steps=a.steps, lr=5e-4, init=a.init, mu_min=a.mu_min,
                         n_train=a.n_train, tag=f"supervised_slip{sfx}")
    test = sim.simulate(a.n_test, seed=2, mu_range=(a.mu_min, 0.8))
    es = EpisodeSet(test, torch.device("cpu"), noise_seed=202)
    traj, t = es.sample_index(50000, torch.Generator().manual_seed(2024))
    slip = torch.from_numpy(test.scene[:, sim.S["mu"]] < 0.2)[traj]
    rows = []
    for name, path in (("v2.1 (no fine-tune)", a.init), ("self-supervised (observations only)", ss_path),
                       ("supervised (truth)", OUT.parent / rep_sup["checkpoint"])):
        net = load(path, torch.device("cpu"))
        with torch.no_grad():
            m_all = evaluate(net, es, traj, t)
            m_slip = evaluate(net, es, traj[slip], t[slip])
        rows.append({"model": name, "h8_p50_mm": m_all["h8"]["all"]["p50_mm"],
                     "h30_p50_mm": m_all["h30"]["all"]["p50_mm"],
                     "h30_p50_mm_slippery": m_slip["h30"]["all"]["p50_mm"],
                     "h30_p90_mm_slippery": m_slip["h30"]["all"]["p90_mm"]})
        print(rows[-1], flush=True)
    js, md = output_paths(a.publish, f"selfsup{sfx}")
    rep = {"harness": "lrn.selfsup", "init": a.init, "n_train": a.n_train, "n_test": a.n_test,
           "steps": a.steps, "mu_min": a.mu_min, "every": a.every, "seed": a.seed, "rows": rows}
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(OUT.parent)}, {md.relative_to(OUT.parent)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
