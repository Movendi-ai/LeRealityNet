"""Experiment E2c (papers/self-training-physical-ai): a twin that reads the physics, and identifies it
per installation from observations.

    python -m lrn.e2c run          # identify, evaluate -> out/results/e2c.json
    python -m lrn.e2c report [--publish]

The model is v3's architecture trained on world v1 with the physical parameters as inputs
(`train --physics-given`: gravity, belt speed, friction, restitution, rolling resistance), 2 seeds
(out/models/v3phys_s*.pt). In E1's reality at strength 1, on E2's test sets, three arms:

- true: each installation's actual parameter values (the ceiling for identification);
- identified: the 5 values learned per installation from its observations only (weights frozen,
  lrn.selfsup.fine_tune mode "phys", early stopping at each candidate's best noise scale); on a new
  installation, identified on arrival from 100 of its held-out observed trajectories (50 more for
  early stopping);
- default: mid-range values for every installation, nothing identified.

Paired against v3 (E1's twin) on the same tracks. Prediction (experiments/plan.md, set before the
runs): identified beats v3 on the training installations (interval below zero), gains at least
-4.0 mm there, and beats v3 on new installations (interval below zero).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import e1
from .model import OUT, load
from .selfsup import PHYS_DEFAULT, Sequences
from .sim2real import matched_errors
from .tracklets import noise_kw

STRENGTH = 1.0
SEEDS = (0, 1)
RESULTS = OUT / "results" / "e2c.json"
ARMS = ("default", "identified", "true")


def model_path(seed: int) -> Path:
    return OUT / "models" / f"v3phys_s{seed}.pt"


def with_physics(d: dict, ep) -> dict:
    """The same observations with each track's true physical parameters in its scene (the true arm)."""
    out = dict(d)
    out["scene"] = ep.scene.astype(np.float32)
    return out


def sets() -> dict:
    """E2's test sets (identical observations to lrn.e1.test_sets), plus the true-physics versions and
    a new-installation identification split (100 fit + 50 early stopping per installation)."""
    ep_val = e1.world(e1.TRAIN_SESSIONS, e1.N_VAL, STRENGTH, "val")
    ep_same = e1.world(e1.TRAIN_SESSIONS, e1.N_TEST, STRENGTH, "test")
    ep_new = e1.world(e1.NEW_SESSIONS, e1.N_TEST, STRENGTH, "test")
    s = {"val": e1.observe(ep_val, 12), "same system": e1.observe(ep_same, 13),
         "new system": e1.observe(ep_new, 14)}
    s["true"] = {k: with_physics(s[k], ep) for k, ep in (("val", ep_val), ("same system", ep_same),
                                                        ("new system", ep_new))}
    arrive = e1.observe(e1.world(e1.NEW_SESSIONS, e1.N_VAL, STRENGTH, "val"), 22)
    n = len(e1.NEW_SESSIONS)
    grp = torch.arange(n).repeat_interleave(e1.N_VAL)
    fit = torch.cat([torch.arange(i * e1.N_VAL, i * e1.N_VAL + 100) for i in range(n)])
    hold = torch.cat([torch.arange(i * e1.N_VAL + 100, (i + 1) * e1.N_VAL) for i in range(n)])
    q = arrive["seqs"]
    s["arrive_fit"] = Sequences(q.z[fit], q.R[fit], q.seen[fit], q.scene[fit], q.every, grp[fit])
    s["arrive_val"] = {"obs": arrive["obs"][hold.numpy()], "truth": arrive["truth"][hold.numpy()],
                       "scene": arrive["scene"][hold.numpy()], "sub": 2, "group": grp[hold]}
    s["groups"] = {"val": torch.arange(len(e1.TRAIN_SESSIONS)).repeat_interleave(e1.N_VAL),
                   "same system": torch.arange(len(e1.TRAIN_SESSIONS)).repeat_interleave(e1.N_TEST),
                   "new system": torch.arange(n).repeat_interleave(e1.N_TEST)}
    return s


def score(net, s: dict, arm: str, new_table=None, train_table=None) -> dict:
    """E1's evaluation, each track reading its installation's parameters as the arm gives them."""
    def prepare(name):
        if arm == "true":
            net.phys_table, net.phys_group = None, None
            return s["true"][name]
        if arm == "default":
            net.phys_table = PHYS_DEFAULT
            net.phys_group = torch.zeros(len(s[name]["obs"]), dtype=torch.long)
        else:
            net.phys_table = new_table if name == "new system" else train_table
            net.phys_group = s["groups"][name]
        return s[name]
    d = prepare("val")
    q = min(e1.Q_GRID,
            key=lambda g: float(np.nanmedian(matched_errors(net, d, noise_kw("q_scale", g), e1.SIGMA_R))))
    out = {"q_scale": q}
    for name in ("same system", "new system"):
        d = prepare(name)
        e = matched_errors(net, d, noise_kw("q_scale", q), e1.SIGMA_R, against="truth")
        out[name] = {"truth_p50_mm": float(np.nanmedian(e)) * 1e3,
                     "per_track_mm": (np.nanmedian(e, axis=1) * 1e3).tolist()}
    return out


class ArriveObs:
    """A new installation's identification data (the RealData interface)."""

    def __init__(self, s):
        self.seqs, self.val = s["arrive_fit"], s["arrive_val"]

    def validate(self, net) -> float:
        net.phys_group = self.val["group"]
        return min(float(np.nanmedian(matched_errors(net, self.val, noise_kw("q_scale", q), e1.SIGMA_R)))
                   for q in e1.Q_GRID) * 1e3


def run() -> dict:
    from .selfsup import fine_tune
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    s = sets()
    for seed in SEEDS:
        path = str(model_path(seed))
        torch.set_grad_enabled(True)
        data = e1.RealityObs(STRENGTH, tune_q=True)
        net_tr, _ = fine_tune(path, data.seqs, steps=1500, batch=256, lr=1e-2, seed=seed,
                              tag=f"e2c_ident_s{seed}", validate=data.validate, every=250, mode="phys")
        train_table = net_tr.phys_table.detach().clone()
        net_new, _ = fine_tune(path, s["arrive_fit"], steps=1500, batch=256, lr=1e-2, seed=seed,
                               tag=f"e2c_arrive_s{seed}", validate=ArriveObs(s).validate, every=250,
                               mode="phys")
        new_table = net_new.phys_table.detach().clone()
        torch.set_grad_enabled(False)
        net = load(path, torch.device("cpu"))
        for arm in ARMS:
            rep["rows"][f"{arm}_s{seed}"] = score(net, s, arm, new_table, train_table)
            r = rep["rows"][f"{arm}_s{seed}"]
            print(f"{arm}_s{seed}: same {r['same system']['truth_p50_mm']:.1f} "
                  f"new {r['new system']['truth_p50_mm']:.1f}", flush=True)
        rep["tables"] = rep.get("tables", {})
        rep["tables"][f"s{seed}"] = {"train": train_table.tolist(), "new": new_table.tolist()}
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(rep))
    return rep


def report(rep: dict, md: Path, e1rows: dict | None = None, e2f: dict | None = None) -> dict:
    """e1rows, e2f: E1's and the E2 rerun's result rows (default: read from out/results)."""
    e1rows = e1rows or json.loads(e1.RESULTS.read_text())["rows"]
    e2f = e2f or json.loads((OUT / "results" / "e2f.json").read_text())["rows"]
    ref = {s: e1rows[e1.tag("twin", STRENGTH, s)] for s in SEEDS}
    rng = np.random.default_rng(0)

    def paired(rows, test):
        x = np.mean([rows[s][test]["per_track_mm"] for s in SEEDS], axis=0)
        y = np.mean([ref[s][test]["per_track_mm"] for s in SEEDS], axis=0)
        d = (x - y)[np.isfinite(x - y)]
        b = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        return float(np.median(d)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
    L = ["# E2c: a twin that reads the physics, identified per installation (E1's reality, strength 1)", "",
         "Generated by `python -m lrn.e2c report`. 0.5 s forecast median error against the truth, mean of 2 "
         "seeds (mm); the difference is the arm minus v3 (E1's twin), paired over tracks, "
         "95 % bootstrap.", "",
         "| arm | same system | vs v3 | new system | vs v3 |", "|---|---|---|---|---|"]
    rows_all = {"v3 (the twin)": ref,
                **{f"physics-given, {a}": {s: rep["rows"][f"{a}_s{s}"] for s in SEEDS} for a in ARMS},
                "v3 free fine-tune (E2)": {s: e2f[f"free_s{s}"] for s in SEEDS}}
    out = {}
    for name, rows in rows_all.items():
        same = np.mean([rows[s]["same system"]["truth_p50_mm"] for s in SEEDS])
        new = np.mean([rows[s]["new system"]["truth_p50_mm"] for s in SEEDS])
        ds, dn = paired(rows, "same system"), paired(rows, "new system")
        c = lambda d, name=name: "-" if name.startswith("v3 (") else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"   # noqa: E731
        L.append(f"| {name} | {same:.1f} | {c(ds)} | {new:.1f} | {c(dn)} |")
        out[name] = {"same": ds, "new": dn}
    idn = out["physics-given, identified"]
    verdict = {"beats_v3_same": idn["same"][2] < 0, "gain_4mm": idn["same"][0] <= -4.0,
               "beats_v3_new": idn["new"][2] < 0}
    L += ["", f"**Prediction** (set before the runs): identified beats v3 on the training installations: "
          f"**{verdict['beats_v3_same']}**; gains -4.0 mm or better there: **{verdict['gain_4mm']}**; "
          f"beats v3 on new installations: **{verdict['beats_v3_new']}**."]
    md.write_text("\n".join(L) + "\n")
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run()
    else:
        root = Path(__file__).resolve().parent.parent
        md = root / "docs" / "results_e2c.md" if a.publish else OUT / "results" / "results_e2c.md"
        print(report(json.loads(RESULTS.read_text()), md), f"-> {md}")


if __name__ == "__main__":
    main()
