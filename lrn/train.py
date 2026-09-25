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

import torch

from . import sim
from .data import H_EVAL, EpisodeSet
from .loop import SEG, WARMUP, loop_nll
from .model import OUT, DynamicsNet, n_params, pick_device
from .predict import gaussian_nll, rollout


def val_p50(net, vs: EpisodeSet, traj, t) -> tuple[float, float]:
    """-> (h = 8 p50, h = 30 p50) in m."""
    net.eval()
    e8, e30 = [], []
    with torch.no_grad():
        for i in range(0, len(traj), 4096):
            b = vs.batch(traj[i:i + 4096], t[i:i + 4096], H_EVAL)
            mean, _ = rollout(net, b.hist, b.scene, H_EVAL)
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
          world: str = "v0", shape_blind: bool = False) -> dict:
    if loop_weight is None:                  # the latent model lives in the loop: weight it fully
        loop_weight = 1.0 if arch == "latent" else 0.3
    dev = pick_device(device)
    torch.manual_seed(seed)
    t0 = time.time()
    # train_kicks > 0: that fraction of training trajectories receives one unphysical push, so the
    # model learns that the unexpected happens (the validation and test sets are unchanged)
    tr = EpisodeSet(sim.simulate(n_train, seed=0, kick_frac=train_kicks, mu_range=(mu_min, 0.8),
                                 world=world), dev)
    vs = EpisodeSet(sim.simulate(n_val, seed=1, world=world), dev, noise_seed=101)
    world_v1 = world != "v0"                   # the model reads v1's geometry: shape and rails
    t_sim = time.time() - t0

    gen = torch.Generator().manual_seed(seed)
    vgen = torch.Generator().manual_seed(12345)
    v_traj, v_t = vs.sample_index(20000, vgen)

    if arch == "latent":
        from .latent import LatentNet
        net = LatentNet(width=width, g_given=g_given, actions=actions, latent=latent,
                        world_v1=world_v1, shape_blind=shape_blind).to(dev)
    else:
        net = DynamicsNet(width=width, g_given=g_given, hist_len=hist_len, fit_inputs=fit_inputs,
                          residual=residual).to(dev)
    if init:                                 # fine-tune from a checkpoint of the same architecture
        net.load_state_dict(torch.load(init, map_location=dev, weights_only=True)["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 1e-5 / lr + (1 - 1e-5 / lr) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    loop_batch = max(64, batch // 4)
    name = tag or f"{net.name}_s{seed}"
    best, best_step, curve = float("inf"), -1, []
    ckpt = OUT / "models" / f"{name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    for step in range(1, steps + 1):
        traj, t = tr.sample_index(batch, gen)
        b = tr.batch(traj, t, horizon)
        if actions:
            mean, sig = rollout(net, b.hist, b.scene, horizon, b.act_hist, b.act_future)
        else:
            mean, sig = rollout(net, b.hist, b.scene, horizon)
        loss = gaussian_nll(mean, sig, b.future)
        if loop_weight > 0:
            lo, hi = tr.t_range
            lt = torch.randint(lo, tr.frames - 1 - WARMUP - SEG + 1, (loop_batch,), generator=gen)
            ltraj = torch.randint(0, tr.n, (loop_batch,), generator=gen)
            loss = loss + loop_weight * loop_nll(net, tr, ltraj, lt, gen, actions=actions)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            p8, p30 = val_p50(net, vs, v_traj, v_t)
            score = math.sqrt(p8 * p30)
            curve.append({"step": step, "loss": loss.item(), "val_h8_p50_mm": p8 * 1e3,
                          "val_h30_p50_mm": p30 * 1e3})
            print(f"[{name}] step {step:6d} loss {loss.item():8.3f} val p50 h8 {p8 * 1e3:6.2f} "
                  f"h30 {p30 * 1e3:6.2f} mm ({time.time() - t1:.0f} s)", flush=True)
            if score < best:
                best, best_step = score, step
                torch.save({"state": net.state_dict(), "g_given": g_given, "width": width, "arch": arch,
                            "actions": actions, "latent": latent, "world_v1": world_v1,
                            "shape_blind": shape_blind,
                            "hist_len": hist_len, "fit_inputs": getattr(net, "fit_inputs", False),
                            "residual": residual}, ckpt)
    report = {"name": name, "seed": seed, "g_given": g_given, "params": n_params(net),
              "width": width, "hist_len": hist_len, "loop_weight": loop_weight,
              "fit_inputs": getattr(net, "fit_inputs", False), "residual": residual, "arch": arch,
              "train_kicks": train_kicks, "actions": actions, "init": init,
              "mu_min": mu_min, "world": world,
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
    ap.add_argument("--tag")
    a = ap.parse_args()
    if a.loop_weight is None:
        a.loop_weight = 1.0 if a.arch == "latent" else 0.3
    r = train(a.seed, a.g_given, a.steps, a.batch, a.horizon, a.lr, a.eval_every, a.device,
              a.n_train, tag=a.tag, width=a.width, hist_len=a.hist, loop_weight=a.loop_weight,
              fit_inputs=a.fit_inputs, residual=a.residual, arch=a.arch, train_kicks=a.train_kicks,
              actions=a.actions, latent=a.latent, init=a.init,
              mu_min=a.mu_min, world=a.world, shape_blind=a.shape_blind)
    print(json.dumps({k: v for k, v in r.items() if k != "curve"}, indent=1))


if __name__ == "__main__":
    main()
