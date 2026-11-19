"""Experiment E7 (papers/self-training-physical-ai, plan.md): a twin that tumbles.

    python -m lrn.e7 data                        # simulate the tumbling tosses once -> out/data/ (~35 min)
    python -m lrn.e7 twins --seed 0              # the tumbling twin, v3's recipe (2-4 h each, no data)
    python -m lrn.e7 run PATH/TO/contact-nets    # the twins scored, anchored fine-tunes -> out/results/
    python -m lrn.e7 report [--publish]          # the tables and the predictions

E6's data and scoring; the twin's simulator is `toss.simulate_tumbling` instead of `simulate_tosses`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import sim
from .e6 import RESULTS as E6_RESULTS
from .e6 import SEEDS, SIGMA_TRACK, TossObs, load_ck, paired, score, tables
from .model import OUT

RESULTS = OUT / "results" / "e7.json"
DATA = OUT / "data"


def tumbling(n: int, seed: int) -> sim.Episodes:
    """simulate_tumbling(n, seed), cached in out/data/ (it is slow: about 0.1 s a toss)."""
    from .toss import simulate_tumbling
    f = DATA / f"e7_tumbling_n{n}_s{seed}.npz"
    if not f.exists():
        ep = simulate_tumbling(n, seed=seed)
        DATA.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, pos=ep.pos, contact=ep.contact, scene=ep.scene, omega=ep.omega, quat=ep.quat)
    z = np.load(f)
    return sim.Episodes(pos=z["pos"], contact=z["contact"], scene=z["scene"], kick_frame=np.full(n, -1),
                        kick_dv=np.zeros((n, 3), np.float32), omega=z["omega"])


def twins(seed: int) -> None:
    from .train import train
    train(seed=seed, world="v1", train_episodes=tumbling(16000, 0), val_episodes=tumbling(2000, 1),
          tag=f"e7_twin_s{seed}")


def run(root: Path) -> dict:
    from .selfsup import fine_tune, from_sim
    from .toss import load
    d = load(root)
    e6 = json.loads(E6_RESULTS.read_text())
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    for s in SEEDS:                                      # E6's arms, as scored there
        for k in ("twin", "self-trained", "anchored"):
            rep["rows"][f"E6 {k} s{s}"] = e6["rows"][f"{k} s{s}"]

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
        if not (OUT / "models" / f"e7_twin_s{s}.json").exists():
            print(f"e7_twin_s{s} still training: the arms wait", flush=True)
            return rep
    obs = TossObs(d)
    mix = from_sim(tumbling(2000, 2), noise=SIGMA_TRACK, every=1)
    for s in SEEDS:
        arm(f"tumbling twin s{s}", lambda s=s: load_ck(OUT / "models" / f"e7_twin_s{s}.pt"))

        def anchored(s=s):
            net, _ = fine_tune(str(OUT / "models" / f"e7_twin_s{s}.pt"), obs.seqs, steps=2000, batch=64,
                               lr=1e-4, seed=s, tag=f"e7_anchored_s{s}", validate=obs.validate, every=250,
                               mix=mix, mix_weight=1.0)
            return net
        arm(f"anchored tumbling s{s}", anchored)
    rep["complete"] = True
    save()
    return rep


def posthoc(root: Path, seed: int) -> None:
    """A seed outside the pre-registration (run after it): its tumbling twin and anchored fine-tune,
    scored the same way, as rows marked post hoc (the verdicts do not read them)."""
    from .selfsup import fine_tune, from_sim
    from .toss import load
    d = load(root)
    rep = json.loads(RESULTS.read_text())
    obs = TossObs(d)
    mix = from_sim(tumbling(2000, 2), noise=SIGMA_TRACK, every=1)
    torch.set_grad_enabled(False)
    twin = load_ck(OUT / "models" / f"e7_twin_s{seed}.pt")
    rep["rows"][f"tumbling twin s{seed} (post hoc)"] = score(twin, d)
    torch.set_grad_enabled(True)
    net, _ = fine_tune(str(OUT / "models" / f"e7_twin_s{seed}.pt"), obs.seqs, steps=2000, batch=64, lr=1e-4,
                       seed=seed, tag=f"e7_anchored_s{seed}", validate=obs.validate, every=250, mix=mix,
                       mix_weight=1.0)
    torch.set_grad_enabled(False)
    rep["rows"][f"anchored tumbling s{seed} (post hoc)"] = score(net, d)
    RESULTS.write_text(json.dumps(rep))
    for k in (f"tumbling twin s{seed} (post hoc)", f"anchored tumbling s{seed} (post hoc)"):
        print(f"{k}: p50 0.25 s {np.median(np.concatenate(rep['rows'][k]['15']['errors'])) * 1e3:.1f} mm")


def verdicts(rep: dict) -> dict:
    below = lambda ci: ci[1] < 0                                                   # noqa: E731
    both = lambda a, b, sel="all": all(below(paired(rep, a.format(s=s), b.format(s=s), sel=sel))  # noqa: E731
                                       for s in SEEDS)
    return {
        "1 the tumbling twin beats E6's twin at 0.25 s (both seeds)":
            both("E6 twin s{s}", "tumbling twin s{s}"),
        "2 the tumbling twin beats E6's twin on impact windows (both seeds)":
            both("E6 twin s{s}", "tumbling twin s{s}", "impact"),
        "3 anchored tumbling beats E6's anchored at 0.25 s (both seeds)":
            both("E6 anchored s{s}", "anchored tumbling s{s}"),
        "4 anchored tumbling beats the tumbling twin at 0.25 s (both seeds)":
            both("tumbling twin s{s}", "anchored tumbling s{s}"),
        "5 the tumbling twin beats E6's self-trained at 0.25 s (both seeds)":
            both("E6 self-trained s{s}", "tumbling twin s{s}")}


def report(publish: bool) -> None:
    rep = json.loads(RESULTS.read_text())
    tb = tables(rep)
    ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"                                  # noqa: E731
    L = ["# E7: a twin that tumbles", "",
         "Generated by `python -m lrn.e7 report`. Pre-registered in "
         "`papers/self-training-physical-ai/experiments/plan.md` (E7). E6's real cube tosses and scoring "
         "(`docs/results_e6.md`); the twin's simulator is a rigid cube that tumbles, with contacts at its "
         "corners (`toss.simulate_tumbling`). Median error (mm) on the 82 test tosses.", "",
         "| model | 0.1 s | 0.25 s | 0.25 s, impact windows | 0.25 s, the rest |", "|---|---|---|---|---|"]
    for k, r in tb.items():
        L.append(f"| {k} | {r[6]['all']:.1f} | {r[15]['all']:.1f} | {r[15]['impact']:.1f} | "
                 f"{r[15]['rest']:.1f} |")
    L += ["", "Paired differences at 0.25 s (95 % intervals over test tosses, mm; negative: the second is "
          "better):", ""]
    pairs = [("E6 twin s{s}", "tumbling twin s{s}", "all"), ("E6 twin s{s}", "tumbling twin s{s}", "impact"),
             ("E6 twin s{s}", "tumbling twin s{s}", "rest"),
             ("E6 anchored s{s}", "anchored tumbling s{s}", "all"),
             ("tumbling twin s{s}", "anchored tumbling s{s}", "all"),
             ("E6 self-trained s{s}", "tumbling twin s{s}", "all")]
    for s in SEEDS:
        for a, b, sel in pairs:
            a_, b_ = a.format(s=s), b.format(s=s)
            if a_ in rep["rows"] and b_ in rep["rows"]:
                where = "" if sel == "all" else f", {sel} windows"
                L.append(f"- {b_} vs {a_}{where}: {ci(paired(rep, a_, b_, sel=sel))}")
    if rep.get("complete"):
        L += ["", "**Predictions** (set before the runs):", ""] + [
            f"- {k}: **{'holds' if x else 'fails'}**" for k, x in verdicts(rep).items()]
    md = (Path(__file__).resolve().parent.parent / "docs" if publish else OUT / "results") / "results_e7.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("data", "twins", "run", "posthoc", "report"))
    ap.add_argument("root", nargs="?", help="a clone of github.com/DAIRLab/contact-nets")
    ap.add_argument("--seed", type=int, default=0, help="twins, posthoc: the seed")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.what == "data":
        for n, seed in ((16000, 0), (2000, 1), (2000, 2)):
            tumbling(n, seed)
            print(f"tumbling tosses: {n} (seed {seed}) ready", flush=True)
    elif a.what == "twins":
        twins(a.seed)
    elif a.what == "posthoc":
        posthoc(Path(a.root), a.seed)
        report(a.publish)
    elif a.what == "run":
        if run(Path(a.root)).get("complete"):
            report(a.publish)
    else:
        report(a.publish)


if __name__ == "__main__":
    main()
