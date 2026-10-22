"""Experiment E2 (papers/self-training-physical-ai): structured self-training. Which part of a
twin-trained model should learn from the system's own observations?

    python -m lrn.e2 queue                    # the training jobs
    python -m lrn.e2 train --arm bias --seed 0
    python -m lrn.e2 eval                     # -> out/results/e2.json
    python -m lrn.e2 report [--publish]

Setting: E1's reality (lrn.e1) at strength 1, 4 installations x 1,000 observed trajectories. Every
arm starts from the twin-trained model (v3) and adapts on observations only, early-stopped on
held-out observations; the noise scale is tuned on held-out observations for every arm (E1's
evaluation). Arms, from the smallest adaptable part to the largest:

1. frozen: E1's twin (re-used from results/e1.json);
2. + R: the measurement noise tuned jointly with the noise scale (evaluation only);
3. bias: the output layer's six biases (lr 3e-3);
4. head: the output layer's acceleration rows (lr 1e-3);
5. l2: all weights with an L2 anchor to the twin's, strength 1 or 100 chosen on held-out
   observations (lr 3e-4);
6. data anchor: E1's anchored arm (re-used);
7. free: all weights from the twin, no anchor (lr 3e-4).

Decision rule (experiments/plan.md, set before the runs): the smallest arm that beats the frozen
model on the same system (paired interval below zero) and is not worse on new systems (paired
interval not above zero). Prediction: small and structured; the free arm the worst on transfer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import e1
from .model import OUT, load
from .sim2real import matched_errors
from .tracklets import noise_kw

STRENGTH = 1.0
SEEDS = (0, 1)
TRAINED = {"bias": dict(mode="bias", lr=3e-3), "head": dict(mode="motion", lr=1e-3),
           "l2_1": dict(mode="all", lr=3e-4, anchor_l2=1.0),
           "l2_100": dict(mode="all", lr=3e-4, anchor_l2=100.0), "free": dict(mode="all", lr=3e-4),
           "memory": dict(mode="h0", lr=3e-3)}
LADDER = ("frozen", "+R", "bias", "memory", "head", "l2", "data anchor", "free")
SIGMA_GRID = (0.0025, 0.005, 0.01, 0.02, 0.04)
RESULTS = OUT / "results" / "e2.json"
RESULTS_FIXED = OUT / "results" / "e2f.json"


def results_path() -> Path:
    return RESULTS_FIXED if FIXED else RESULTS


FIXED = False                                  # set by --fixed: the rerun with the selection fixed


def prefix() -> str:
    return "e2f" if FIXED else "e2"


def path(arm: str, seed: int) -> Path:
    return OUT / "models" / f"{prefix()}_{arm}_s{seed}.pt"


def train_arm(arm: str, seed: int, steps: int | None = None) -> Path:
    """FIXED: early stopping scores each candidate at its best noise scale on the held-out
    observations (the rerun); otherwise at a fixed scale of 4 (the first E2)."""
    from .selfsup import fine_tune
    data = e1.RealityObs(STRENGTH, tune_q=FIXED)
    kw = TRAINED[arm]
    fine_tune(str(e1.model_path("twin", STRENGTH, seed)), data.seqs, steps=steps or 3000, batch=256,
              seed=seed, tag=f"{prefix()}_{arm}_s{seed}", validate=data.validate,
              every=250 if steps is None else max(1, steps // 2), **kw)
    return path(arm, seed)


def queue() -> list[str]:
    flag = " --fixed" if FIXED else ""
    return [f"python -m lrn.e2{flag} train --arm {a} --seed {s}" for a in TRAINED for s in SEEDS
            if not path(a, s).exists()]


def evaluate_r(net, sets: dict) -> dict:
    """E1's evaluation with the measurement noise tuned too (jointly with the noise scale, on the
    held-out observations)."""
    best, score = None, float("inf")
    for so in SIGMA_GRID:
        for q in e1.Q_GRID:
            v = float(np.nanmedian(matched_errors(net, sets["val"], noise_kw("q_scale", q), so)))
            if v < score:
                best, score = (q, so), v
    q, so = best
    out = {"q_scale": q, "sigma_obs": so}
    for name in ("same system", "new system"):
        e = matched_errors(net, sets[name], noise_kw("q_scale", q), so, against="truth")
        out[name] = {"truth_p50_mm": float(np.nanmedian(e)) * 1e3,
                     "truth_p90_mm": float(np.nanquantile(e, 0.9)) * 1e3,
                     "per_track_mm": (np.nanmedian(e, axis=1) * 1e3).tolist()}
    return out


def evaluate_all() -> dict:
    rep = json.loads(results_path().read_text()) if results_path().exists() else {"rows": {}}
    rep["fixed"] = FIXED
    e1rows = json.loads(e1.RESULTS.read_text())["rows"]
    torch.set_grad_enabled(False)
    sets = None
    for seed in SEEDS:
        rep["rows"][f"frozen_s{seed}"] = e1rows[e1.tag("twin", STRENGTH, seed)]
        rep["rows"][f"data anchor_s{seed}"] = e1rows[e1.tag("anchored", STRENGTH, seed)]
        rep["rows"][f"self from scratch_s{seed}"] = e1rows[e1.tag("self", STRENGTH, seed)]
        if f"+R_s{seed}" not in rep["rows"]:
            sets = sets or e1.test_sets(STRENGTH)
            rep["rows"][f"+R_s{seed}"] = evaluate_r(load(str(e1.model_path("twin", STRENGTH, seed)),
                                                         torch.device("cpu")), sets)
        for arm in TRAINED:
            k = f"{arm}_s{seed}"
            if k in rep["rows"] or not path(arm, seed).exists():
                continue
            sets = sets or e1.test_sets(STRENGTH)
            net = load(str(path(arm, seed)), torch.device("cpu"))
            rep["rows"][k] = ({**evaluate_memory(net, sets)} if arm == "memory"
                              else {**e1.evaluate(net, sets), "val_obs_mm": e1_val(net, sets)})
            print(f"{k:>16s}: same {rep['rows'][k]['same system']['truth_p50_mm']:6.1f} mm, "
                  f"new {rep['rows'][k]['new system']['truth_p50_mm']:6.1f} mm", flush=True)
            results_path().parent.mkdir(parents=True, exist_ok=True)
            results_path().write_text(json.dumps(rep))
    results_path().write_text(json.dumps(rep))
    return rep


def evaluate_memory(net, sets: dict) -> dict:
    """E1's evaluation for E2b: on the training installations each track starts from its
    installation's memory (the test sets hold the 4 installations in order); on new installations
    from zero (the twin)."""
    from .tracklets import noise_kw as nk
    groups = {"val": torch.arange(len(e1.TRAIN_SESSIONS)).repeat_interleave(e1.N_VAL),
              "same system": torch.arange(len(e1.TRAIN_SESSIONS)).repeat_interleave(e1.N_TEST),
              "new system": None}
    net.h0_group = groups["val"]
    scores = {g: float(np.nanmedian(matched_errors(net, sets["val"], nk("q_scale", g), e1.SIGMA_R)))
              for g in e1.Q_GRID}
    q = min(scores, key=scores.get)
    out = {"q_scale": q}
    for name in ("same system", "new system"):
        net.h0_group = groups[name]
        e = matched_errors(net, sets[name], nk("q_scale", q), e1.SIGMA_R, against="truth")
        out[name] = {"truth_p50_mm": float(np.nanmedian(e)) * 1e3,
                     "truth_p90_mm": float(np.nanquantile(e, 0.9)) * 1e3,
                     "per_track_mm": (np.nanmedian(e, axis=1) * 1e3).tolist()}
    return out


def e1_val(net, sets) -> float:
    """The held-out observation score (no truth) at E1's validation noise scale: picks the L2
    anchor's strength."""
    qs = e1.Q_GRID if FIXED else (4.0,)             # the rerun: at the candidate's best noise scale
    return min(float(np.nanmedian(matched_errors(net, sets["val"], noise_kw("q_scale", q), e1.SIGMA_R)))
               for q in qs) * 1e3


def rows_of(rep: dict, arm: str) -> list | None:
    if arm == "l2":                            # the anchor strength chosen on held-out observations
        out = []
        for s in SEEDS:
            cand = [rep["rows"].get(f"l2_{lam}_s{s}") for lam in (1, 100)]
            cand = [c for c in cand if c is not None]
            if not cand:
                return None
            out.append(min(cand, key=lambda c: c["val_obs_mm"]))
        return out
    rows = [rep["rows"].get(f"{arm}_s{s}") for s in SEEDS]
    return None if any(r is None for r in rows) else rows


def paired(rep: dict, arm: str, test: str):
    a, f = rows_of(rep, arm), rows_of(rep, "frozen")
    if a is None:
        return None
    x = np.mean([r[test]["per_track_mm"] for r in a], axis=0)
    y = np.mean([r[test]["per_track_mm"] for r in f], axis=0)
    d = (x - y)[np.isfinite(x - y)]
    rng = np.random.default_rng(0)
    b = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
    return float(np.median(d)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(rep: dict, md: Path, fixed: bool | None = None) -> dict:
    """fixed: the rerun with the selection fixed (default: as recorded in rep, else --fixed)."""
    fixed = rep.get("fixed", FIXED) if fixed is None else fixed
    L = ["# E2: structured self-training (E1's reality, strength 1)"
         + (", rerun with the selection fixed" if fixed else ""), "",
         "Generated by `python -m lrn.e2 report`. Every arm starts from the twin-trained model and adapts "
         "on observations only; 0.5 s forecast median error against the truth, mean of 2 seeds (mm); the "
         "difference is the arm minus the frozen model, paired over tracks, 95 % bootstrap.", "",
         "| arm (smallest to largest) | same system | vs frozen | new system | vs frozen |",
         "|---|---|---|---|---|"]
    winner = None
    for arm in LADDER + ("self from scratch",):
        rows = rows_of(rep, arm)
        if rows is None:                       # an arm this run did not have (memory came later)
            continue
        same = np.mean([r["same system"]["truth_p50_mm"] for r in rows])
        new = np.mean([r["new system"]["truth_p50_mm"] for r in rows])
        ds, dn = paired(rep, arm, "same system"), paired(rep, arm, "new system")
        c = lambda d, arm=arm: "-" if arm == "frozen" else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"   # noqa: E731
        L.append(f"| {arm} | {same:.1f} | {c(ds)} | {new:.1f} | {c(dn)} |")
        if winner is None and arm in LADDER[1:] and ds[2] < 0 and dn[1] <= 0:
            winner = arm
    L += ["", "**Decision rule:** the smallest arm that beats the frozen model on the same system and is "
          f"not worse on new systems: **{winner or 'none'}**."]
    md.write_text("\n".join(L) + "\n")
    return {"winner": winner}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("queue", "train", "eval", "report"))
    ap.add_argument("--arm", choices=tuple(TRAINED))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--fixed", action="store_true",
                    help="the rerun: early stopping at each candidate's best noise scale")
    a = ap.parse_args()
    global FIXED
    FIXED = a.fixed
    if a.cmd == "queue":
        print("\n".join(queue()))
    elif a.cmd == "train":
        print(f"-> {train_arm(a.arm, a.seed, a.steps)}")
    elif a.cmd == "eval":
        evaluate_all()
    else:
        root = Path(__file__).resolve().parent.parent
        name = "results_e2_fixed.md" if FIXED else "results_e2.md"
        md = root / "docs" / name if a.publish else OUT / "results" / name
        print(report(json.loads(results_path().read_text()), md), f"-> {md}")


if __name__ == "__main__":
    main()
