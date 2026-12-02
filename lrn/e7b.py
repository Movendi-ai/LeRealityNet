"""Experiment E7b (papers/self-training-physical-ai, plan.md): E7's tumbling twin with a stable recipe.

    python -m lrn.e7b twins --seed 0             # the stable tumbling twin (3-4 h each, no real data)
    python -m lrn.e7b run PATH/TO/contact-nets   # the twins scored, anchored fine-tunes -> out/results/
    python -m lrn.e7b report [--publish]         # the tables and the predictions

E7's data, twin and anchored recipe; the twin's training changes in two ways only: lr 5e-4 instead of
2e-3, and a guard that skips spikes (`train(guard=10)`). Seeds 0, 1 and 2.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .e6 import RESULTS as E6_RESULTS
from .e6 import SIGMA_TRACK, TossObs, load_ck, paired, score, tables
from .e7 import RESULTS as E7_RESULTS
from .e7 import tumbling
from .model import OUT

RESULTS = OUT / "results" / "e7b.json"
SEEDS = (0, 1, 2)
LR, GUARD = 5e-4, 10.0
REF = "E6 twin s0"                       # E6's better twin: the reference for every seed


def twins(seed: int) -> None:
    from .train import train
    train(seed=seed, world="v1", train_episodes=tumbling(16000, 0), val_episodes=tumbling(2000, 1),
          lr=LR, guard=GUARD, tag=f"e7b_twin_s{seed}")


def trained(seed: int) -> dict | None:
    f = OUT / "models" / f"e7b_twin_s{seed}.json"
    return json.loads(f.read_text()) if f.exists() else None


def stable(curve: list[dict]) -> bool:
    """Every evaluation finite, and none after step 2,000 above 3x the best score so far."""
    best = math.inf
    for c in curve:
        s = math.sqrt(c["val_h8_p50_mm"] * c["val_h30_p50_mm"]) if all(
            math.isfinite(c[k]) for k in ("val_h8_p50_mm", "val_h30_p50_mm")) else math.nan
        if not math.isfinite(s) or (c["step"] > 2000 and s > 3 * best):
            return False
        best = min(best, s)
    return True


def run(root: Path) -> dict:
    from .selfsup import fine_tune, from_sim
    from .toss import load
    d = load(root)
    e6, e7 = json.loads(E6_RESULTS.read_text()), json.loads(E7_RESULTS.read_text())
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    for s in (0, 1):                                     # earlier arms, as scored there
        rep["rows"][f"E6 twin s{s}"] = e6["rows"][f"twin s{s}"]
        rep["rows"][f"E6 anchored s{s}"] = e6["rows"][f"anchored s{s}"]
    rep["rows"]["E7 tumbling twin s0"] = e7["rows"]["tumbling twin s0"]

    def save():
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(rep))

    def arm(name, make):
        if name not in rep["rows"]:
            torch.set_grad_enabled(True)
            net = make()
            torch.set_grad_enabled(False)
            rep["rows"][name] = score(net, d)
            p50 = np.median(np.concatenate(rep["rows"][name]["15"]["errors"])) * 1e3
            print(f"{name}: p50 0.25 s {p50:.1f} mm", flush=True)
            save()

    for s in SEEDS:
        if trained(s) is None:
            print(f"e7b_twin_s{s} still training: the arms wait", flush=True)
            return rep
    obs = TossObs(d)
    mix = from_sim(tumbling(2000, 2), noise=SIGMA_TRACK, every=1)
    for s in SEEDS:
        arm(f"stable twin s{s}", lambda s=s: load_ck(OUT / "models" / f"e7b_twin_s{s}.pt"))

        def anchored(s=s):
            net, _ = fine_tune(str(OUT / "models" / f"e7b_twin_s{s}.pt"), obs.seqs, steps=2000, batch=64,
                               lr=1e-4, seed=s, tag=f"e7b_anchored_s{s}", validate=obs.validate, every=250,
                               mix=mix, mix_weight=1.0)
            return net
        arm(f"anchored stable s{s}", anchored)
    rep["recipe"] = {str(s): {"stable": stable(trained(s)["curve"]), "skipped": trained(s)["skipped"],
                              "best_step": trained(s)["best_step"],
                              "best_val_score_mm": trained(s)["best_val_score_mm"]} for s in SEEDS}
    rep["complete"] = True
    save()
    return rep


def verdicts(rep: dict) -> dict:
    below = lambda ci: ci[1] < 0                                                   # noqa: E731
    above = lambda ci: ci[0] > 0                                                   # noqa: E731
    rc = rep["recipe"]
    return {
        "1 the stable recipe trains every seed to the end without diverging":
            all(rc[str(s)]["stable"] for s in SEEDS),
        "2 every stable twin reaches 0.40 mm or better on the simulated validation":
            all(rc[str(s)]["best_val_score_mm"] <= 0.40 for s in SEEDS),
        "3 every stable twin beats E6's twin on the windows without an impact":
            all(below(paired(rep, REF, f"stable twin s{s}", sel="rest")) for s in SEEDS),
        "4 every stable twin is worse than E6's twin on the impact windows":
            all(above(paired(rep, REF, f"stable twin s{s}", sel="impact")) for s in SEEDS),
        "5 anchored beats its stable twin at 0.25 s, every seed":
            all(below(paired(rep, f"stable twin s{s}", f"anchored stable s{s}")) for s in SEEDS)}


def report(publish: bool) -> None:
    rep = json.loads(RESULTS.read_text())
    tb = tables(rep)
    ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"                                  # noqa: E731
    L = ["# E7b: the tumbling twin with a stable recipe", "",
         "Generated by `python -m lrn.e7b report`. Pre-registered in "
         "`papers/self-training-physical-ai/experiments/plan.md` (E7b). E7's tumbling twin and anchored "
         f"recipe (`docs/results_e7.md`); the twin trains at lr {LR:g} instead of 2e-3, with a guard that "
         f"skips a step whose gradient norm is above {GUARD:g} times the recent median (from step 1,000). "
         "E6's real cube tosses and scoring; median error (mm) on the 82 test tosses.", "",
         "| model | 0.1 s | 0.25 s | 0.25 s, impact windows | 0.25 s, the rest |", "|---|---|---|---|---|"]
    for k, r in tb.items():
        L.append(f"| {k} | {r[6]['all']:.1f} | {r[15]['all']:.1f} | {r[15]['impact']:.1f} | "
                 f"{r[15]['rest']:.1f} |")
    if "recipe" in rep:
        L += ["", "Training (simulated tumbling tosses):", ""]
        for s, r in rep["recipe"].items():
            L.append(f"- seed {s}: {'stable' if r['stable'] else 'diverged'}, {r['skipped']} steps skipped, "
                     f"kept step {r['best_step']}, {r['best_val_score_mm']:.2f} mm on the simulated "
                     "validation")
    L += ["", "Paired differences at 0.25 s (95 % intervals over test tosses, mm; negative: the second is "
          "better):", ""]
    for s in SEEDS:
        t, an = f"stable twin s{s}", f"anchored stable s{s}"
        for a, b, sel in ((REF, t, "all"), (REF, t, "impact"), (REF, t, "rest"), (t, an, "all"),
                          ("E6 anchored s0", an, "all")):
            if a in rep["rows"] and b in rep["rows"]:
                where = "" if sel == "all" else f", {sel} windows"
                L.append(f"- {b} vs {a}{where}: {ci(paired(rep, a, b, sel=sel))}")
    if rep.get("complete"):
        L += ["", "**Predictions** (set before the runs):", ""] + [
            f"- {k}: **{'holds' if x else 'fails'}**" for k, x in verdicts(rep).items()]
    md = (Path(__file__).resolve().parent.parent / "docs" if publish else OUT / "results") / "results_e7b.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("twins", "run", "report"))
    ap.add_argument("root", nargs="?", help="a clone of github.com/DAIRLab/contact-nets")
    ap.add_argument("--seed", type=int, default=0, help="twins: the seed")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.what == "twins":
        twins(a.seed)
    elif a.what == "run":
        if run(Path(a.root)).get("complete"):
            report(a.publish)
    else:
        report(a.publish)


if __name__ == "__main__":
    main()
