"""Experiment E8 (papers/self-training-physical-ai, plan.md): the impacts, with the orientation observed.

    python -m lrn.e8 diag PATH/TO/contact-nets [--part train|val] [--quick]   # the diagnostic (no test)
    python -m lrn.e8 twins --seed 0             # the oriented tumbling twin (about 2 h each, no real data)
    python -m lrn.e8 run PATH/TO/contact-nets   # R, the twins scored, anchored fine-tunes -> out/results/
    python -m lrn.e8 report [--publish]         # the tables and the predictions

The diagnostic starts the tumbling simulator (`toss.tumble`) from the tracked state (position,
orientation, velocity, spin, interpolated to the anchor's time) at 60 Hz anchors and scores its
position 0.25 s later: with the rig's restitution and friction, over a grid of both, and with the
orientation or the spin taken away. R, the reference row, is the same simulator with the rig's
parameters from every scored anchor of the test tosses. The arms are E7b's stable tumbling twin and
anchored recipe, with the model reading where the cube will touch (`toss.touch_offset`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .e6 import HORIZONS, SIGMA_TRACK, WARMUP, TossObs, load_ck, paired, score, tables
from .e7 import DATA, tumbling
from .e7b import GUARD, LR, SEEDS, stable
from .e7b import RESULTS as E7B_RESULTS
from .model import OUT
from .sim import DT
from .toss import E_RIG, HALF, MU_RIG, TOSS_DT, _rot, load, touch_offset, tumble

RESULTS = OUT / "results" / "e8.json"
H = 15                                   # 0.25 s at 60 Hz
REF = "E6 twin s0"


# --- the tracked state ----------------------------------------------------------------------------

def _files(root: Path) -> list[Path]:
    return sorted((root / "data" / "tosses_processed").glob("*.pt"), key=lambda f: int(f.stem))


def state_at(x: np.ndarray, t: float):
    """The tracked state at time t (s), interpolated between the 148 Hz frames: p, v (m, m/s), w (rad/s,
    world frame), q (unit, real part first)."""
    u = min(t / TOSS_DT, len(x) - 1.0)
    k = min(int(u), len(x) - 2)
    a = u - k
    x0, x1 = x[k], x[k + 1]
    q0, q1 = x0[3:7], x1[3:7] * (1.0 if np.dot(x0[3:7], x1[3:7]) >= 0 else -1.0)
    q = (1 - a) * q0 + a * q1
    q /= np.linalg.norm(q)
    lerp = (1 - a) * x0 + a * x1
    w_body = lerp[10:13]                                  # the dataset's spin is in the body frame
    return lerp[:3] * HALF, lerp[7:10] * HALF, _rot(q[None])[0] @ w_body, q


def table_height(root: Path, d: dict) -> float:
    """The table's height in the tracker's frame: the training tosses' median resting centre, minus
    the half-width."""
    files = _files(root)
    rest = [torch.load(files[i], weights_only=True)[0][-1, 2].item() * HALF
            for i in np.flatnonzero(d["split"] == "train")]
    return float(np.median(rest) - HALF)


def tracked_states(root: Path, d: dict, part: str, every: int = 2):
    """Anchors every `every` model frames of each toss of `part`: the tracked state, the observed
    position 0.25 s later, and whether an impact falls between (z relative to the table)."""
    files, z0 = _files(root), table_height(root, d)
    P, V, W, Q, Y, imp = [], [], [], [], [], []
    for i in np.flatnonzero(d["split"] == part):
        x = torch.load(files[i], weights_only=True)[0].double().numpy()
        for t in range(0, d["length"][i] - H, every):
            p, v, w, q = state_at(x, t * DT)
            P.append(p)
            V.append(v)
            W.append(w)
            Q.append(q)
            Y.append(d["pos"][i, t + H])
            imp.append(bool(d["impact"][i, t + 1:t + H + 1].any()))
    off = np.array([0.0, 0.0, z0])
    return np.array(P) - off, np.array(V), np.array(W), np.array(Q), np.array(Y) - off, np.array(imp)


def diag(root: Path, part: str, quick: bool) -> None:
    if part == "test":
        raise SystemExit("the diagnostic does not read the test tosses")
    d = load(root)
    P, V, W, Q, Y, imp = tracked_states(root, d, part)
    print(f"{part}: {len(P)} anchors, {imp.mean():.2f} with an impact in the next 0.25 s")

    def show(label, q=Q, w=W, e=E_RIG, mu=MU_RIG):
        pos, *_ = tumble(P, V, w, q, H, e=e, mu=mu)
        err = np.linalg.norm(pos[:, -1] - Y, axis=1) * 1e3
        print(f"{label:34s} impact {np.median(err[imp]):5.1f}  the rest {np.median(err[~imp]):5.1f} mm",
              flush=True)

    cv = np.linalg.norm(P + V * H * DT - Y, axis=1) * 1e3
    print(f"{'constant velocity':34s} impact {np.median(cv[imp]):5.1f}  the rest "
          f"{np.median(cv[~imp]):5.1f} mm")
    show(f"tracked state, rig (e {E_RIG}, mu {MU_RIG})")
    rng = np.random.default_rng(0)
    qr = rng.normal(size=Q.shape)
    qr /= np.linalg.norm(qr, axis=1, keepdims=True)
    show("tracked state, no spin", w=0 * W)
    show("random orientation, tracked spin", q=qr)
    show("random orientation, no spin", q=qr, w=0 * W)
    if quick:
        return
    for e in (0.0, 0.25, 0.4, 0.55, 0.7):
        for mu in (0.1, 0.14, 0.16, 0.18, 0.2, 0.22, 0.3, 0.5):
            show(f"tracked state, e {e:.2f} mu {mu:.2f}", e=e, mu=mu)


# --- R, the laws given the tracked state ----------------------------------------------------------

def reference(root: Path, d: dict, part: str = "test") -> dict:
    """R on one part of the split (the test tosses), in E6's scoring format: per horizon, per toss,
    the error (m) from every anchor E6 scores (frame f from WARMUP while f + h is inside the toss) and
    whether its window holds an impact."""
    files, z0 = _files(root), table_height(root, d)
    idx = np.flatnonzero(d["split"] == part)
    rows, P, V, W, Q = [], [], [], [], []
    for b, i in enumerate(idx):
        x = torch.load(files[i], weights_only=True)[0].double().numpy()
        for f in range(WARMUP, d["length"][i] - min(HORIZONS)):
            p, v, w, q = state_at(x, f * DT)
            rows.append((b, i, f))
            P.append(p - [0.0, 0.0, z0])
            V.append(v)
            W.append(w)
            Q.append(q)
    pos, *_ = tumble(np.array(P), np.array(V), np.array(W), np.array(Q), max(HORIZONS))
    pos = pos + np.array([0.0, 0.0, z0], np.float32)
    out = {}
    for h in HORIZONS:
        err, impact = [[] for _ in idx], [[] for _ in idx]
        for r, (b, i, f) in enumerate(rows):
            if f + h < d["length"][i]:
                err[b].append(float(np.linalg.norm(pos[r, h - 1] - d["pos"][i, f + h])))
                impact[b].append(bool(d["impact"][i, f + 1:f + h + 1].any()))
        out[str(h)] = {"errors": err, "impact": impact}
    return out


# --- the arms -------------------------------------------------------------------------------------

def oriented(n: int, seed: int):
    """E7's simulated tumbling tosses with where the cube will touch, frame by frame (ep.orient)."""
    ep = tumbling(n, seed)
    quat = np.load(DATA / f"e7_tumbling_n{n}_s{seed}.npz")["quat"]
    ep.orient = np.concatenate([touch_offset(quat[k:k + 1000]) for k in range(0, n, 1000)])
    return ep


def twins(seed: int) -> None:
    from .train import train
    train(seed=seed, world="v1", train_episodes=oriented(16000, 0), val_episodes=oriented(2000, 1),
          lr=LR, guard=GUARD, orient=True, tag=f"e8_twin_s{seed}")


def trained(seed: int) -> dict | None:
    f = OUT / "models" / f"e8_twin_s{seed}.json"
    return json.loads(f.read_text()) if f.exists() else None


def run(root: Path) -> dict:
    from .selfsup import fine_tune, from_sim
    d = load(root)
    e7b = json.loads(E7B_RESULTS.read_text())
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    for k in [REF] + [f"{a} s{s}" for s in SEEDS for a in ("stable twin", "anchored stable")]:
        rep["rows"][k] = e7b["rows"][k]                     # earlier arms, as scored there

    def save():
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(rep))

    def report_row(name):
        p50 = np.median(np.concatenate([x for x in rep["rows"][name]["15"]["errors"] if x])) * 1e3
        print(f"{name}: p50 0.25 s {p50:.1f} mm", flush=True)

    if "R" not in rep["rows"]:
        rep["rows"]["R"] = reference(root, d)
        report_row("R")
        save()

    def arm(name, make):
        if name not in rep["rows"]:
            torch.set_grad_enabled(True)
            net = make()
            torch.set_grad_enabled(False)
            rep["rows"][name] = score(net, d)
            report_row(name)
            save()

    for s in SEEDS:
        if trained(s) is None:
            print(f"e8_twin_s{s} still training: the arms wait", flush=True)
            return rep
    obs = TossObs(d)
    mix = from_sim(oriented(2000, 2), noise=SIGMA_TRACK, every=1)
    for s in SEEDS:
        arm(f"oriented twin s{s}", lambda s=s: load_ck(OUT / "models" / f"e8_twin_s{s}.pt"))

        def anchored(s=s):
            net, _ = fine_tune(str(OUT / "models" / f"e8_twin_s{s}.pt"), obs.seqs, steps=2000, batch=64,
                               lr=1e-4, seed=s, tag=f"e8_anchored_s{s}", validate=obs.validate, every=250,
                               mix=mix, mix_weight=1.0)
            return net
        arm(f"anchored oriented s{s}", anchored)
    rep["recipe"] = {str(s): {"stable": stable(trained(s)["curve"]), "skipped": trained(s)["skipped"],
                              "best_step": trained(s)["best_step"],
                              "best_val_score_mm": trained(s)["best_val_score_mm"]} for s in SEEDS}
    rep["complete"] = True
    save()
    return rep


def verdicts(rep: dict) -> dict:
    below = lambda ci: ci[1] < 0                                                   # noqa: E731
    every = lambda a, b, sel: all(below(paired(rep, a.format(s=s), b.format(s=s), sel=sel))  # noqa: E731
                                  for s in SEEDS)
    return {
        "1 the oriented twin beats the stable tumbling twin on the impact windows, every seed":
            every("stable twin s{s}", "oriented twin s{s}", "impact"),
        "2 anchored oriented beats anchored stable on the impact windows, every seed":
            every("anchored stable s{s}", "anchored oriented s{s}", "impact"),
        "3 anchored oriented beats anchored stable at 0.25 s, every seed":
            every("anchored stable s{s}", "anchored oriented s{s}", "all"),
        "4 anchored oriented beats E6's twin on the impact windows, every seed":
            every(REF, "anchored oriented s{s}", "impact"),
        "5 R beats anchored oriented on the impact windows, every seed":
            every("anchored oriented s{s}", "R", "impact")}


def report(publish: bool) -> None:
    rep = json.loads(RESULTS.read_text())
    tb = tables(rep)
    ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"                                  # noqa: E731
    L = ["# E8: the impacts, with the orientation observed", "",
         "Generated by `python -m lrn.e8 report`. Pre-registered in "
         "`papers/self-training-physical-ai/experiments/plan.md` (E8). E7b's stable tumbling twin and "
         "anchored recipe (`docs/results_e7b.md`); the model also reads where the cube will touch, "
         "from the tracked orientation (`toss.touch_offset`). **R** is a reference, not a model: the "
         "tumbling simulator with the rig's parameters, started from the dataset's tracked state at every "
         "scored anchor (hand-written physics given the full state; never shipped). E6's real cube tosses "
         "and scoring; median error (mm) on the 82 test tosses.", "",
         "| model | 0.1 s | 0.25 s | 0.25 s, impact windows | 0.25 s, the rest |", "|---|---|---|---|---|"]
    for k, r in tb.items():
        L.append(f"| {k} | {r[6]['all']:.1f} | {r[15]['all']:.1f} | {r[15]['impact']:.1f} | "
                 f"{r[15]['rest']:.1f} |")
    if "recipe" in rep:
        L += ["", "Training (simulated tumbling tosses, with the orientation):", ""]
        for s, r in rep["recipe"].items():
            L.append(f"- seed {s}: {'stable' if r['stable'] else 'diverged'}, {r['skipped']} steps skipped, "
                     f"kept step {r['best_step']}, {r['best_val_score_mm']:.2f} mm on the simulated "
                     "validation")
    L += ["", "Paired differences at 0.25 s (95 % intervals over test tosses, mm; negative: the second is "
          "better):", ""]
    for s in SEEDS:
        t, an = f"oriented twin s{s}", f"anchored oriented s{s}"
        for a, b, sel in ((f"stable twin s{s}", t, "impact"), (f"stable twin s{s}", t, "all"),
                          (f"anchored stable s{s}", an, "impact"), (f"anchored stable s{s}", an, "all"),
                          (REF, an, "impact"), (an, "R", "impact")):
            if a in rep["rows"] and b in rep["rows"]:
                where = "" if sel == "all" else f", {sel} windows"
                L.append(f"- {b} vs {a}{where}: {ci(paired(rep, a, b, sel=sel))}")
    if rep.get("complete"):
        L += ["", "**Predictions** (set before the runs):", ""] + [
            f"- {k}: **{'holds' if x else 'fails'}**" for k, x in verdicts(rep).items()]
    md = (Path(__file__).resolve().parent.parent / "docs" if publish else OUT / "results") / "results_e8.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("diag", "twins", "run", "report"))
    ap.add_argument("root", nargs="?", help="a clone of github.com/DAIRLab/contact-nets")
    ap.add_argument("--part", default="train", choices=("train", "val", "test"))
    ap.add_argument("--quick", action="store_true", help="diag: without the parameter grid")
    ap.add_argument("--seed", type=int, default=0, help="twins: the seed")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.what == "diag":
        diag(Path(a.root), a.part, a.quick)
    elif a.what == "twins":
        twins(a.seed)
    elif a.what == "run":
        if run(Path(a.root)).get("complete"):
            report(a.publish)
    else:
        report(a.publish)


if __name__ == "__main__":
    main()
