"""E2c on the real recordings: the physics-given model with its physical parameters identified from the
real training takes (papers/self-training-physical-ai/experiments/plan.md).

    python -m lrn.e2c_real TAKES --extra OTHER_SESSION     # -> out/results/e2c_real.json, a table

The benchmark's own protocol (lrn.tracklets): the fixed split, benchmark linking, the noise scale
tuned on the training takes, the 8 test takes, paired over tracks against v3. Arms, for each of the
physics-given model's seeds (out/models/v3phys_s*.pt): default parameters; parameters identified from
the fit takes' observations (the weights frozen; early stopping on the validation takes at each
candidate's best noise scale). One installation, so one set of 5 numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import CHECKPOINTS, OUT, load
from .selfsup import PHYS_DEFAULT
from .take import Take
from .tracklets import (
    Q_SCALE_GRID,
    extract,
    noise_kw,
    paired_bootstrap,
    sequences,
    split,
    summary,
    track_errors,
    tune,
)

SEEDS = (0, 1)


def set_physics(net, table) -> None:
    """Every track (the benchmark runs them one at a time) reads this installation's parameters."""
    net.phys_table = table
    net.phys_group = torch.zeros(1, dtype=torch.long)


def main() -> None:
    from .selfsup import fine_tune
    ap = argparse.ArgumentParser()
    ap.add_argument("takes")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--fix-g", action="store_true",
                    help="post hoc: gravity known (9.81 m/s^2) and fixed; the other 4 parameters identified")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                    help="parameter values estimated directly (g, vb, mu, e, crr); "
                         "used as they are with --no-identify")
    ap.add_argument("--no-identify", action="store_true", help="score the given values only")
    ap.add_argument("--name", help="results file name (out/results/<name>.json)")
    ap.add_argument("--belt-speed", type=float,
                    help="post hoc: the belt speed measured (m/s) and fixed, with gravity; "
                         "3 parameters identified")
    a = ap.parse_args()
    init = PHYS_DEFAULT.clone()
    if a.fix_g or a.belt_speed:
        init[0, 0] = 0.981                                     # 9.81 m/s^2, normalised by 10
    if a.belt_speed:
        init[0, 1] = a.belt_speed / 0.5
    from .latent import PHYSICS, PHYSICS_SCALE
    for kv in a.set:
        k, val = kv.split("=")
        init[0, PHYSICS.index(k)] = float(val) / PHYSICS_SCALE[PHYSICS.index(k)]
    root = Path(a.takes)
    names = sorted(d.name for d in root.iterdir() if (d / "index.json").exists())
    train, test = split(names)
    fit, val = split(train)
    frames_of, tracks = {}, {}
    for n in names:
        tk = Take(root / n)
        frames_of[n] = len(tk)
        tracks[n] = extract(tk, n)
        if n == names[0]:
            args = (1.0, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
    tr_tracks = [t for n in train for t in tracks[n]]
    te_tracks = [t for n in test for t in tracks[n]]
    fit_tracks = [t for n in fit for t in tracks[n]]
    val_tracks = [t for n in val for t in tracks[n]]
    extra = {}
    for p in a.extra:
        tk = Take(p)
        frames_of[Path(p).name] = len(tk)
        extra[Path(p).name] = (extract(tk, Path(p).name),
                               (1.0, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps))

    def score(net):
        torch.set_grad_enabled(False)
        q, _ = tune(tr_tracks, frames_of, net, "q_scale", Q_SCALE_GRID, *args)
        errs = track_errors(te_tracks, frames_of, net, noise_kw("q_scale", q), *args)
        out = {**summary(errs), "q_scale": q, "errors": [e.tolist() for e in errs]}
        for name, (trs, ex_args) in extra.items():
            out[name] = summary(track_errors(trs, frames_of, net, noise_kw("q_scale", q), *ex_args))
        return out

    rep = {"rows": {}, "tables": {}, "given": init.tolist()}
    v3 = load(str(CHECKPOINTS / "v3_s0.pt"), torch.device("cpu"))
    rep["rows"]["v3"] = score(v3)
    seqs = sequences(fit_tracks, *args)
    seqs.group = torch.zeros(len(seqs), dtype=torch.long)

    def validate(net):
        net.phys_group = torch.zeros(1, dtype=torch.long)
        return min(summary(track_errors(val_tracks, frames_of, net, noise_kw("q_scale", q), *args))["p50_mm"]
                   for q in Q_SCALE_GRID)
    for seed in SEEDS:
        path = str(OUT / "models" / f"v3phys_s{seed}.pt")
        net = load(path, torch.device("cpu"))
        set_physics(net, init)
        rep["rows"][f"default_s{seed}"] = score(net)
        if a.no_identify:
            r = rep["rows"][f"default_s{seed}"]
            r["vs_v3"] = paired_bootstrap([np.asarray(e) for e in rep["rows"]["v3"]["errors"]],
                                          [np.asarray(e) for e in r["errors"]])
            print(f"given_s{seed}: p50 {r['p50_mm']:.1f} p90 {r['p90_mm']:.1f} "
                  f"vs v3 {r['vs_v3']['p50_diff_ci_mm']} "
                  + " ".join(f"{n} {r[n]['p50_mm']:.1f}" for n in extra), flush=True)
            continue
        torch.set_grad_enabled(True)
        ident, _ = fine_tune(path, seqs, steps=1000, batch=64, lr=1e-2, seed=seed, tag=f"e2c_real_s{seed}",
                             validate=validate, every=100, mode="phys", phys_init=init,
                             phys_fixed=(0, 1) if a.belt_speed else (0,) if a.fix_g else ())
        table = ident.phys_table.detach().clone()
        rep["tables"][f"s{seed}"] = table.tolist()
        net = load(path, torch.device("cpu"))
        set_physics(net, table)
        rep["rows"][f"identified_s{seed}"] = score(net)
        for k in (f"default_s{seed}", f"identified_s{seed}"):
            r = rep["rows"][k]
            r["vs_v3"] = paired_bootstrap([np.asarray(e) for e in rep["rows"]["v3"]["errors"]],
                                          [np.asarray(e) for e in r["errors"]])
            print(f"{k}: p50 {r['p50_mm']:.1f} p90 {r['p90_mm']:.1f} vs v3 {r['vs_v3']['p50_diff_ci_mm']} "
                  + " ".join(f"{n} {r[n]['p50_mm']:.1f}" for n in extra), flush=True)
    print(f"v3: p50 {rep['rows']['v3']['p50_mm']:.1f} " + " ".join(f"{n} {rep['rows']['v3'][n]['p50_mm']:.1f}"
                                                                  for n in extra), flush=True)
    out = OUT / "results" / (f"{a.name}.json" if a.name else "e2c_real_gvb.json" if a.belt_speed
                             else "e2c_real_g.json" if a.fix_g else "e2c_real.json")
    out.write_text(json.dumps(rep))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
