"""Train LatentNet (v2 architecture; the defaults give v2.1, 20k steps) or DynamicsNet (--arch mlp)
by the Gaussian NLL of the truth: in the loop (the Kalman filter through random occlusions) and
over an H-frame open-loop rollout.

    python -m lrn.train --seed 0                # -> out/models/learned_s0.pt
    python -m lrn.train --seed 0 --g-given      # the ceiling row

Model selection: the geometric mean of the validation set's h = 8 and h = 30 position error p50,
checked every --eval-every steps on a fixed 20 k-window sample; the best checkpoint is kept.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from . import sim
from .data import H_EVAL, EpisodeSet
from .loop import SEG, WARMUP, loop_nll
from .model import OUT, DynamicsNet, n_params, pick_device
from .predict import gaussian_nll, rollout


def _orient(net, b):
    """E8: the batch's orientation history, for a model that reads it."""
    return b.orient_hist if getattr(net, "reads_orient", False) else None


def val_p50(net, vs: EpisodeSet, traj, t) -> tuple[float, float]:
    """-> (h = 8 p50, h = 30 p50) in m."""
    net.eval()
    e8, e30 = [], []
    with torch.no_grad():
        for i in range(0, len(traj), 4096):
            b = vs.batch(traj[i:i + 4096], t[i:i + 4096], H_EVAL)
            mean, _ = rollout(net, b.hist, b.scene, H_EVAL, orient=_orient(net, b))
            e = (mean - b.future).norm(dim=-1)
            e8.append(e[:, 7])
            e30.append(e[:, -1])
    net.train()
    return torch.cat(e8).median().item(), torch.cat(e30).median().item()


def train(seed: int = 0, g_given: bool = False, steps: int = 20000, batch: int = 1024,
          horizon: int = 30, lr: float = 2e-3, eval_every: int = 500, device: str = "cpu",
          n_train: int = 16000, n_val: int = 2000, tag: str | None = None, width: int = 128,
          hist_len: int = 32, loop_weight: float | None = None, fit_inputs: bool = False,
          residual: bool = True, arch: str = "latent", train_kicks: float = 0.0,
          actions: bool = False, latent: int = 64, init: str | None = None, mu_min: float = 0.2,
          world: str = "v0", shape_blind: bool = False, real: str | None = None,
          real_weight: float = 0.5, real_batch: int = 64, sim_weight: float = 1.0,
          sensor: str = "ideal", scenes: str = "all", real_takes: int | None = None,
          train_episodes=None, val_episodes=None, real_data=None, physics_given: bool = False,
          contacts: bool = False, contact_rest: bool = False, loop_seg: int = SEG,
          guard: float | None = None, orient: bool = False) -> dict:
    """real: a directory of recorded takes; its training takes (tracklets.RealData) add a
    self-supervised term (the likelihood of the observations, no truth) with weight real_weight, and
    the checkpoint kept is the best on the real validation takes among those within 5 % of the best
    simulated validation score. sim_weight 0: real data only (the simulated set is still built, for
    its validation score, but not trained on; the checkpoint is the best on the real validation).
    train_episodes, val_episodes, real_data: given datasets instead of the simulator's (lrn.e1:
    another world's episodes with truth, and observation sequences with a validate(net) score).
    guard: skip a step (no update) when its loss or gradient is not finite, or, from step 1,000, when
    its gradient norm before clipping is above guard times the median of the last 200 steps' norms,
    skipped ones included, so that a lasting shift is followed and only an outlier is dropped (E7b).
    orient (E8): the latent model reads the episodes' orientation feature (train_episodes.orient)."""
    if loop_weight is None:                  # the latent model lives in the loop: weight it fully
        loop_weight = 1.0 if arch == "latent" else 0.3
    dev = pick_device(device)
    torch.manual_seed(seed)
    t0 = time.time()
    # train_kicks > 0: that fraction of training trajectories receives one unphysical push, so the
    # model learns that the unexpected happens (the validation and test sets are unchanged)
    if train_episodes is not None:
        ep_tr = train_episodes
    elif scenes == "all":
        ep_tr = sim.simulate(n_train, seed=0, kick_frac=train_kicks, mu_range=(mu_min, 0.8), world=world)
    else:                                      # the deployment's scenes: spheres between guide rails
        ep_tr = sim.simulate(5 * n_train, seed=0, kick_frac=train_kicks, mu_range=(mu_min, 0.8), world=world)
        keep = np.flatnonzero((ep_tr.scene[:, sim.S["shape"]] == 1) & (ep_tr.scene[:, sim.S["rail_w"]] > 0))
        keep = keep[:n_train]
        ep_tr = sim.Episodes(**{k: (v[keep] if isinstance(v, np.ndarray) else v)
                                for k, v in vars(ep_tr).items()})
        print(f"training scenes: {len(keep)} spheres between rails", flush=True)
    tr = EpisodeSet(ep_tr, dev, sensor=sensor)
    tr.h_max = horizon
    vs = EpisodeSet(val_episodes if val_episodes is not None else sim.simulate(n_val, seed=1, world=world),
                    dev, noise_seed=101)
    world_v1 = world != "v0"                   # the model reads v1's geometry: shape and rails
    t_sim = time.time() - t0
    rd = draw_real = None
    if real_data is not None:
        from .selfsup import _sampler, loop_obs_nll, rollout_obs_nll
        rd = real_data
        print(rd, flush=True)
    elif real:
        from .selfsup import _sampler, loop_obs_nll, rollout_obs_nll
        from .tracklets import RealData
        rd = RealData(real, n_fit=real_takes)
        print(rd, flush=True)

    gen = torch.Generator().manual_seed(seed)
    vgen = torch.Generator().manual_seed(12345)
    v_traj, v_t = vs.sample_index(20000, vgen)

    if arch == "latent":
        from .latent import LatentNet
        net = LatentNet(width=width, g_given=g_given, actions=actions, latent=latent,
                        world_v1=world_v1, shape_blind=shape_blind, physics_given=physics_given,
                        contacts=contacts, contact_rest=contact_rest, orient=orient).to(dev)
    else:
        net = DynamicsNet(width=width, g_given=g_given, hist_len=hist_len, fit_inputs=fit_inputs,
                          residual=residual).to(dev)
    if init:                                 # fine-tune from a checkpoint of the same architecture
        net.load_state_dict(torch.load(init, map_location=dev, weights_only=True)["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1e-5 / lr + (1 - 1e-5 / lr) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    if rd is not None:
        draw_real = _sampler(rd.seqs, torch.Generator().manual_seed(seed + 1000), real_batch)
    loop_batch = max(64, batch // 4)
    name = tag or f"{net.name}_s{seed}"
    best, best_step, curve, states = float("inf"), -1, [], {}
    norms, skipped = [], 0
    ckpt = OUT / "models" / f"{name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    for step in range(1, steps + 1):
        loss = torch.zeros((), device=dev)
        if sim_weight > 0:
            traj, t = tr.sample_index(batch, gen)
            b = tr.batch(traj, t, horizon)
            if actions:
                mean, sig = rollout(net, b.hist, b.scene, horizon, b.act_hist, b.act_future,
                                    orient=_orient(net, b))
            else:
                mean, sig = rollout(net, b.hist, b.scene, horizon, orient=_orient(net, b))
            loss = sim_weight * gaussian_nll(mean, sig, b.future)
        if loop_weight > 0 and sim_weight > 0:
            lo, hi = tr.t_range
            lt = torch.randint(lo, tr.frames - 1 - WARMUP - loop_seg + 1, (loop_batch,), generator=gen)
            ltraj = torch.randint(0, tr.n, (loop_batch,), generator=gen)
            lt, ltraj = lt.to(dev), ltraj.to(dev)
            loss = loss + sim_weight * loop_weight * loop_nll(net, tr, ltraj, lt, gen, actions=actions,
                                                               seg=loop_seg)
        if draw_real is not None:
            i, t, li, lt = draw_real()
            loss = loss + real_weight * (rollout_obs_nll(net, rd.seqs, i, t)
                                         + loop_obs_nll(net, rd.seqs, li, lt))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        finite = math.isfinite(norm) and math.isfinite(loss.item())
        if guard is not None and (not finite or (step > 1000 and norm > guard * float(np.median(norms)))):
            skipped += 1                       # a spike: the step is not taken
        else:
            opt.step()
        if finite:
            norms = (norms + [norm])[-200:]
        sched.step()
        if step % eval_every == 0 or step == steps:
            p8, p30 = val_p50(net, vs, v_traj, v_t)
            score = math.sqrt(p8 * p30)
            point = {"step": step, "loss": loss.item(), "val_h8_p50_mm": p8 * 1e3,
                     "val_h30_p50_mm": p30 * 1e3}
            if guard is not None:
                point.update(skipped=skipped, grad_norm_median=float(np.median(norms)) if norms else None)
            if rd is not None:
                net.eval()
                with torch.no_grad():
                    point["real_val_p50_mm"] = rd.validate(net)
                net.train()
            curve.append(point)
            print(f"[{name}] step {step:6d} loss {loss.item():8.3f} val p50 h8 {p8 * 1e3:6.2f} "
                  f"h30 {p30 * 1e3:6.2f} mm" + (f", real {point['real_val_p50_mm']:.1f} mm" if rd else "")
                  + (f", skipped {skipped}" if guard is not None else "")
                  + f" ({time.time() - t1:.0f} s)", flush=True)
            meta = {"g_given": g_given, "physics_given": physics_given, "contacts": contacts,
                    "orient": orient,
                    "contact_rest": contact_rest, "width": width, "arch": arch,
                    "actions": actions, "latent": latent,
                    "world_v1": world_v1, "shape_blind": shape_blind, "hist_len": hist_len,
                    "fit_inputs": getattr(net, "fit_inputs", False), "residual": residual}
            if rd is not None:                 # chosen at the end: every evaluated state is kept
                states[step] = {k: v.detach().clone() for k, v in net.state_dict().items()}
            elif score < best:
                best, best_step = score, step
                torch.save({"state": net.state_dict(), **meta}, ckpt)
    if rd is not None:                         # best real score among states within 5 % of the best sim
        sim_score = {c["step"]: math.sqrt(c["val_h8_p50_mm"] * c["val_h30_p50_mm"]) / 1e3 for c in curve}
        ok = [c for c in curve if sim_weight == 0 or sim_score[c["step"]] <= 1.05 * min(sim_score.values())]
        best_step = min(ok, key=lambda c: c["real_val_p50_mm"])["step"]
        best = sim_score[best_step]
        torch.save({"state": states[best_step], **meta}, ckpt)
        print(f"[{name}] kept step {best_step}: sim {best * 1e3:.2f} mm, real "
              f"{next(c for c in curve if c['step'] == best_step)['real_val_p50_mm']:.1f} mm", flush=True)
    report = {"name": name, "seed": seed, "g_given": g_given, "params": n_params(net),
              "width": width, "hist_len": hist_len, "loop_weight": loop_weight,
              "fit_inputs": getattr(net, "fit_inputs", False), "residual": residual, "arch": arch,
              "train_kicks": train_kicks, "actions": actions, "init": init,
              "mu_min": mu_min, "world": world, "real": str(rd) if rd is not None else None,
              "real_weight": real_weight if rd is not None else None, "sim_weight": sim_weight,
              "sensor": sensor, "scenes": scenes,
              "guard": guard, "skipped": skipped if guard is not None else None,
              "device": str(dev), "steps": steps, "batch": batch, "horizon": horizon, "lr": lr,
              "n_train": n_train, "n_val": n_val, "sim_s": round(t_sim, 1),
              "train_s": round(time.time() - t1, 1), "best_val_score_mm": best * 1e3,
              "best_step": best_step, "curve": curve, "checkpoint": str(ckpt.relative_to(OUT.parent))}
    (OUT / "models" / f"{name}.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--g-given", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--hist", type=int, default=32, help="history frames the network reads (<= 32)")
    ap.add_argument("--loop-weight", type=float, default=None,
                    help="weight of the in-loop (Kalman filter) loss; default 1.0 for latent, 0.3 for mlp")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cpu")  # small MLP: CPU beats MPS here (about 0.13 s/step)
    ap.add_argument("--n-train", type=int, default=16000)
    ap.add_argument("--fit-inputs", action="store_true", help="physics-informed inputs: quadratic fits")
    ap.add_argument("--no-residual", dest="residual", action="store_false",
                    help="v1 design: no residual on the 32-frame quadratic fit (v1.1 default: residual)")
    ap.add_argument("--arch", default="latent", choices=["latent", "mlp"],
                    help="mlp: reads a 32-frame window; latent: a persistent recurrent state per body")
    ap.add_argument("--train-kicks", type=float, default=0.0,
                    help="fraction of training trajectories with one unphysical push")
    ap.add_argument("--actions", action="store_true",
                    help="latent model reads commanded pushes as actions (use with --train-kicks)")
    ap.add_argument("--latent", type=int, default=64, help="latent size per body (LatentNet)")
    ap.add_argument("--init", help="fine-tune from this checkpoint")
    ap.add_argument("--mu-min", type=float, default=0.2,
                    help="lowest training friction (the benchmark's is 0.2; "
                         "the first real take fits 0.01-0.02)")
    ap.add_argument("--world", default="v0", choices=sim.WORLDS,
                    help="v1: rolling spheres and spinning boxes (the model is told each body's shape)")
    ap.add_argument("--shape-blind", action="store_true",
                    help="world v1 without telling the model each body's shape "
                         "(the ablation; rails still given)")
    ap.add_argument("--real",
                    help="a directory of recorded takes: also train on its training takes (no truth)")
    ap.add_argument("--real-weight", type=float, default=0.5)
    ap.add_argument("--real-takes", type=int, help="use only the first n real fit takes (learning curve)")
    ap.add_argument("--sim-weight", type=float, default=1.0, help="0: train on the real takes only")
    ap.add_argument("--sensor", default="ideal", choices=("ideal", "matched"),
                    help="matched: train on the real rig's sensor statistics (drift, 30 fps, 10 mm R)")
    ap.add_argument("--scenes", default="all", choices=("all", "spheres-rails"),
                    help="spheres-rails: train only on the deployment's scenes (spheres between rails)")
    ap.add_argument("--physics-given", action="store_true",
                    help="the model reads the physical parameters "
                         "(g, belt speed, friction, restitution, crr)")
    ap.add_argument("--contacts", action="store_true",
                    help="E5, the hybrid: rail and support contacts applied explicitly in the filter")
    ap.add_argument("--contact-rest", action="store_true",
                    help="E5b: the contact layer with the simulator's resting threshold on the support")
    ap.add_argument("--loop-seg", type=int, default=SEG,
                    help=f"frames per loop training segment (default {SEG}; 138 = the whole trajectory "
                         "after the first history and warm-up)")
    ap.add_argument("--tag")
    a = ap.parse_args()
    if a.loop_weight is None:
        a.loop_weight = 1.0 if a.arch == "latent" else 0.3
    r = train(a.seed, a.g_given, a.steps, a.batch, a.horizon, a.lr, a.eval_every, a.device,
              a.n_train, tag=a.tag, width=a.width, hist_len=a.hist, loop_weight=a.loop_weight,
              fit_inputs=a.fit_inputs, residual=a.residual, arch=a.arch, train_kicks=a.train_kicks,
              actions=a.actions, latent=a.latent, init=a.init,
              mu_min=a.mu_min, world=a.world, shape_blind=a.shape_blind, real=a.real,
              real_weight=a.real_weight, sim_weight=a.sim_weight, sensor=a.sensor,
              scenes=a.scenes, real_takes=a.real_takes, physics_given=a.physics_given,
              contacts=a.contacts, contact_rest=a.contact_rest, loop_seg=a.loop_seg)
    print(json.dumps({k: v for k, v in r.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
