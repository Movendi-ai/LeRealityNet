"""The predictor gate: open-loop position error on the held-out test trajectories, by regime.

    python -m lrn.gate            # baselines + your models (or the shipped ones) -> out/results/
    python -m lrn.gate --publish  # -> results/gate.json, docs/results.md (the published tables)

Rows: cv (floor), bal_g (analytic gravity with the TRUE g, no contact), ca (constant acceleration
from a quadratic fit of the last 32 frames: gravity estimated on the fly), each trained model.
Numbers: position error |p_roll(h) - p_true(t+h)| p50 / p90 in mm at h = 8 (0.133 s) and
h = 30 (0.5 s); for models with a variance head, the per-axis
coverage of the 1- and 2-sigma intervals (Gaussian: 0.683 / 0.954).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import subprocess
import time

import torch

from . import sim
from .data import REGIMES, EpisodeSet
from .model import OUT, load, model_paths, output_paths, pick_device
from .predict import Ballistic, ConstantVelocity, QuadraticFit, rollout

HORIZONS = (8, 30)
ROOT = OUT.parent


def evaluate(pred, es: EpisodeSet, traj, t, chunk: int = 8192) -> dict:
    hmax = max(HORIZONS)
    errs, cov1, cov2, nlls = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(traj), chunk):
            b = es.batch(traj[i:i + chunk], t[i:i + chunk], hmax)
            mean, sig = rollout(pred, b.hist, b.scene, hmax)
            e = mean - b.future
            errs.append(e.norm(dim=-1))                             # (B, H)
            if sig is not None:
                z = (e / sig).abs()
                cov1.append((z <= 1).float().mean(-1))
                cov2.append((z <= 2).float().mean(-1))
                # proper scoring rule: Gaussian negative log density of the truth (nats, summed over axes)
                nlls.append((0.5 * (e / sig) ** 2 + torch.log(sig) + 0.5 * math.log(2 * math.pi)).sum(-1))
    err = torch.cat(errs)
    c1 = torch.cat(cov1) if cov1 else None
    c2 = torch.cat(cov2) if cov2 else None
    nll = torch.cat(nlls) if nlls else None
    gen = torch.Generator().manual_seed(99)
    out = {}
    for h in HORIZONS:
        reg = es.regime(traj, t, h)
        rows = {}
        for name in ("all",) + REGIMES:
            m = torch.ones_like(reg, dtype=torch.bool) if name == "all" else reg == REGIMES.index(name)
            if m.sum() == 0:
                continue
            eh = err[m, h - 1]
            row = {"n": int(m.sum()), "p50_mm": eh.median().item() * 1e3,
                   "p90_mm": eh.quantile(0.9).item() * 1e3}
            if name == "all":                  # bootstrap 95 % interval of the median, by trajectory
                row["p50_ci_mm"] = [x * 1e3 for x in traj_bootstrap(eh, traj, es.n, gen)]
            if c1 is not None:
                row["cov1"] = c1[m, h - 1].mean().item()
                row["cov2"] = c2[m, h - 1].mean().item()
                row["nll"] = nll[m, h - 1].mean().item()
            rows[name] = row
        out[f"h{h}"] = rows
    return out


def traj_bootstrap(err: torch.Tensor, traj: torch.Tensor, n_traj: int, gen: torch.Generator,
                   reps: int = 500) -> tuple[float, float]:
    """95 % interval of the median when windows are grouped by trajectory: resample trajectories
    with replacement (windows of one trajectory are not independent) and take the weighted median."""
    order = err.argsort()
    e_sorted, t_sorted = err[order], traj[order]
    counts = torch.multinomial(torch.ones(n_traj), n_traj * reps, replacement=True, generator=gen)
    counts = torch.bincount(counts.reshape(reps, n_traj).add(torch.arange(reps)[:, None] * n_traj).ravel(),
                            minlength=reps * n_traj).reshape(reps, n_traj).float()
    w = counts[:, t_sorted]                                           # (reps, windows)
    cw = w.cumsum(1)
    half = cw[:, -1:] / 2
    k = torch.searchsorted(cw, half).clamp(max=len(err) - 1).squeeze(1)
    meds = e_sorted[k]
    return meds.quantile(0.025).item(), meds.quantile(0.975).item()


def resources(pred, es: EpisodeSet) -> dict:
    """Parameters and CPU inference latency of one process-model call (one frame), per body."""
    out = {"params": sum(p.numel() for p in pred.parameters()) if hasattr(pred, "parameters") else 0}
    with torch.no_grad():
        for b in (1, 1024):
            hist = es.obs[:b, :32].clone() if b <= es.n else es.obs[:, :32].repeat(b // es.n + 1, 1, 1)[:b]
            scene = es.scene[:len(hist)]
            v = torch.zeros(len(hist), 3)
            if getattr(pred, "recurrent", False):         # one frame = predict + latent update
                h = pred.init_latent(len(hist), hist.device)
                seen = torch.ones(len(hist), dtype=torch.bool)

                def call(h=h, hist=hist, scene=scene, v=v, seen=seen):
                    pred.accel_latent(h, hist[:, -1], v, scene)
                    pred.update_latent(h, v, seen, hist[:, -1], v, scene)
            else:
                def call(hist=hist, scene=scene, v=v):
                    pred.accel(hist, v, scene)
            for _ in range(5):
                call()
            t0 = time.perf_counter()
            reps = 200 if b == 1 else 50
            for _ in range(reps):
                call()
            dt = (time.perf_counter() - t0) / reps
            out[f"us_per_call_b{b}"] = dt * 1e6
            out[f"us_per_body_b{b}"] = dt * 1e6 / len(hist)
    return out


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def results_md(report: dict) -> str:
    world = report.get("world", "v0")
    name = "gate" if world == "v0" else f"gate_{world}"
    lines = [f"# LeRealityNet results{'' if world == 'v0' else f' (world {world})'}", "",
             f"Generated by `python -m lrn.gate{'' if world == 'v0' else f' --world {world}'}` "
             f"({report['date']}, git {report['git']}, device "
             f"{report['device']}); every number below is from `results/{name}.json` (written with "
             f"`--publish`). The \"all\" p50 carries a bootstrap 95 % interval. Test set: "
             f"{report['n_traj']} trajectories (sim seed 2, world {report.get('world', 'v0')}), "
             f"{report['n_windows']} windows, fixed "
             f"observation noise (seed 202).", ""]
    for h in HORIZONS:
        lines += [f"## Position error at h = {h} ({h / sim.FPS:.3f} s), p50 / p90 mm", ""]
        regs = ["all"] + [r for r in REGIMES if r in report["rows"][0]["metrics"][f"h{h}"]]
        counts = report["rows"][0]["metrics"][f"h{h}"]
        lines.append("| predictor | " + " | ".join(f"{r} (n={counts[r]['n']})" for r in regs) + " |")
        lines.append("|---|" + "---|" * len(regs))
        for row in report["rows"]:
            m = row["metrics"][f"h{h}"]
            cells = [f"{m[r]['p50_mm']:.1f} / {m[r]['p90_mm']:.1f}" for r in regs]
            ci = m["all"].get("p50_ci_mm")
            if ci:
                cells[0] += f" [{ci[0]:.2f}, {ci[1]:.2f}]"
            lines.append(f"| {row['name']} | " + " | ".join(cells) + " |")
        lines.append("")
        cal = [r for r in report["rows"] if "cov1" in r["metrics"][f"h{h}"]["all"]]
        if cal:
            lines += [f"Calibration at h = {h}: per-axis coverage of 1 / 2 sigma "
                      "(Gaussian 0.683 / 0.954), and the Gaussian NLL of the truth (nats, a proper "
                      "scoring rule, lower is better)", "",
                      "| predictor | " + " | ".join(regs) + " |", "|---|" + "---|" * len(regs)]
            for row in cal:
                m = row["metrics"][f"h{h}"]
                lines.append(f"| {row['name']} | " + " | ".join(
                    f"{m[r]['cov1']:.2f} / {m[r]['cov2']:.2f}, NLL {m[r]['nll']:.2f}" for r in regs) + " |")
            lines.append("")
    if any("by_shape" in r for r in report["rows"]):
        lines += ["## By shape (the same windows, split by the body's shape), p50 / p90 mm", "",
                  "| predictor | " + " | ".join(f"{k} h = {h}" for k in ("sphere", "box") for h in HORIZONS)
                  + " |", "|---|" + "---|" * (2 * len(HORIZONS))]
        for row in report["rows"]:
            b = row["by_shape"]
            lines.append(f"| {row['name']} | " + " | ".join(
                f"{b[k][f'h{h}']['all']['p50_mm']:.1f} / {b[k][f'h{h}']['all']['p90_mm']:.1f}"
                for k in ("sphere", "box") for h in HORIZONS) + " |")
        lines.append("")
    lines += ["## Resources (CPU, one process-model call = one frame)", "",
              "| predictor | parameters | µs per call, 1 body | µs per body, batch of 1024 |",
              "|---|---|---|---|"]
    for row in report["rows"]:
        r = row["resources"]
        lines.append(f"| {row['name']} | {r['params']:,} | {r['us_per_call_b1']:.0f} | "
                     f"{r['us_per_body_b1024']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")   # reproducible everywhere
    ap.add_argument("--windows", type=int, default=100000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--models", nargs="*",
                    help="checkpoints (default: out/models/*.pt, else the shipped release, checkpoints/v3)")
    ap.add_argument("--publish", action="store_true",
                    help="write results/gate.json and docs/results.md (the published, tracked tables)")
    ap.add_argument("--world", default="v0", choices=sim.WORLDS,
                    help="v1: rolling spheres and spinning boxes (-> gate_v1, with a per-shape split)")
    a = ap.parse_args()
    dev = pick_device(a.device)

    ep = sim.simulate(a.n_test, seed=2, world=a.world)
    es = EpisodeSet(ep, dev, noise_seed=202)
    traj, t = es.sample_index(a.windows, torch.Generator().manual_seed(2024))
    preds = [ConstantVelocity(), Ballistic(), QuadraticFit()]
    paths = model_paths(a.models)
    names = {}
    for p in paths:
        net = load(p, dev)
        names[id(net)] = p.stem
        preds.append(net)

    rows = []
    for pred in preds:
        name = names.get(id(pred), pred.name)
        rows.append({"name": name, "metrics": evaluate(pred, es, traj, t), "resources": resources(pred, es)})
        m = rows[-1]["metrics"]
        print(f"{name:>14s}  h8 all p50 {m['h8']['all']['p50_mm']:7.1f} mm   "
              f"h30 all p50 {m['h30']['all']['p50_mm']:7.1f} mm", flush=True)
        if a.world != "v0":                   # the same windows, split by the body's shape
            sph = torch.from_numpy(ep.scene[:, sim.S["shape"]] == 1)[traj]
            rows[-1]["by_shape"] = {k: evaluate(pred, es, traj[sel], t[sel])
                                    for k, sel in (("sphere", sph), ("box", ~sph))}
            split = "   ".join(f"{k} h30 all p50 {v['h30']['all']['p50_mm']:6.1f} mm"
                               for k, v in rows[-1]["by_shape"].items())
            print(" " * 16 + split, flush=True)

    report = {"harness": "lrn.gate", "date": _dt.datetime.now().isoformat(timespec="minutes"),
              "git": git_sha(), "device": str(dev), "n_traj": a.n_test, "n_windows": a.windows,
              "world": a.world, "rows": rows}
    js, md = output_paths(a.publish, "gate" if a.world == "v0" else f"gate_{a.world}")
    js.write_text(json.dumps(report, indent=1))
    md.write_text(results_md(report))
    print(f"-> {js.relative_to(ROOT)}, {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
