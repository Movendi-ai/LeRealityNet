"""Experiment E4 (papers/self-training-physical-ai): real data from other days, and a new shape (eggs).

    python -m lrn.e4 TAKES_DIR --object eggs|balls     # -> out/results/e4_<object>.json

Clean single-object takes of one kind, split by day (the takes' names carry the date): eggs train on
16 Sep, validate on 17 Sep, test on 23 Sep; balls train on 22 Sep, validate on 16 Sep, test on 23 Sep.
The real-take benchmark's protocol (lrn.tracklets: benchmark linking, the
noise scale tuned on the training day, the 0.5 s forecast against the next observation, paired over
tracks); the models are told the object is a sphere. Arms: constant velocity; v3; v3 fine-tuned on the
training day with simulated observations mixed in (data anchor, 2 seeds); a model self-trained from
scratch on the training day (2 seeds); the physics-given model (2 seeds) with gravity 9.81 and each
day's belt speed estimated directly from that day's tracks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import CHECKPOINTS, OUT, load
from .predict import ConstantVelocity
from .take import Take
from .tracklets import (
    Q_SCALE_GRID,
    SIGMA_A_GRID,
    extract,
    noise_kw,
    paired_bootstrap,
    sequences,
    summary,
    track_errors,
    tune,
)

# per object: the take list (the survey's clean single-object takes of that kind; eggs and balls share
# days, so the list, not the date, decides) and the split by day, fixed before any run
OBJECTS = {"eggs": {"list": "egg_takes.txt",
                    "days": {"train": "20260916", "val": "20260917", "test": "20260923"}},
           "balls": {"list": "ball_takes.txt",
                     "days": {"train": "20260922", "val": "20260916", "test": "20260923"}}}
SEEDS = (0, 1)


def load_day(root: Path, day: str, allowed: set):
    """-> tracks, frames_of, geometry args (shape sphere, rails and fps of the day's first take), names."""
    names = sorted(d.name for d in root.iterdir() if d.name.startswith(f"rec-{day}") and d.name in allowed
                   and (d / ".done").exists())
    tracks, frames_of, args = [], {}, None
    for n in names:
        tk = Take(root / n)
        frames_of[n] = len(tk)
        tracks += extract(tk, n)
        if args is None:
            args = (1.0, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
    return tracks, frames_of, args, names


def belt_speed(tracks, fps: float) -> float:
    """The day's belt speed estimated directly: the median over tracks of each track's median forward
    speed (tracks are turned to move toward +x)."""
    v = [np.median(np.diff(t.z[:, 0]) / np.diff(t.frames) * fps) for t in tracks if len(t.frames) > 2]
    return float(np.median(v))


class DayObs:
    """The training day as a self-supervised dataset (the RealData interface), early stopping on the
    validation day at each candidate's best noise scale."""

    def __init__(self, fit, val):
        self.fit_tracks, self.frames_of, self.args = fit
        self.val_tracks, vframes, self.val_args = val
        self.frames_of = {**self.frames_of, **vframes}
        self.seqs = sequences(self.fit_tracks, *self.args)
        self.seqs.group = torch.zeros(len(self.seqs), dtype=torch.long)

    def __repr__(self) -> str:
        return f"egg takes: {len(self.fit_tracks)} training tracks, {len(self.val_tracks)} validation tracks"

    def validate(self, net) -> float:
        if getattr(net, "phys_table", None) is not None:
            net.phys_group = torch.zeros(1, dtype=torch.long)
        return min(summary(track_errors(self.val_tracks, self.frames_of, net, noise_kw("q_scale", q),
                                        *self.val_args))["p50_mm"] for q in Q_SCALE_GRID)


def verdicts(rep: dict) -> dict:
    """The four predictions (papers/self-training-physical-ai/experiments/plan.md, E4), from the paired
    p50 intervals: (1) v3 beats constant velocity (its interval below zero); (2) no self-trained seed
    beats v3 (no interval below zero); (3) no data-anchored seed is worse than v3 (no interval above
    zero); (4) no physics-given seed is worse than v3 (no interval above zero)."""
    rows = rep["rows"]
    ci = lambda k, ref: rows[k][f"vs_{ref}"]["p50_diff_ci_mm"]                        # noqa: E731
    pick = lambda word: [k for k in rows if word in k]                                 # noqa: E731
    return {"1 v3 beats constant velocity": ci("v3", "constant_velocity")[1] < 0,
            "2 self-trained does not beat v3": all(ci(k, "v3")[1] >= 0 for k in pick("self-trained")),
            "3 data-anchored not worse than v3": all(ci(k, "v3")[0] <= 0 for k in pick("data-anchored")),
            "4 physics-given not worse than v3": all(ci(k, "v3")[0] <= 0 for k in pick("physics-given"))}


def report(rep: dict, md: Path) -> dict:
    v = verdicts(rep)
    d = rep["days"]
    L = [f"# E4: {rep['object']}, split by day "
         f"(train {d['train']}, validate {d['val']}, test {d['test']})", "",
         "Generated by `python -m lrn.e4 --report`. The real-take benchmark's protocol: the 0.5 s forecast "
         "against the next observation on the test day, the noise scale tuned on the training day; the "
         "intervals are paired bootstrap 95 % intervals over tracks "
         "(negative: better than the reference).", "",
         "| model | p50 (mm) | p90 (mm) | vs v3: p50 difference | vs constant velocity: p50 difference |",
         "|---|---|---|---|---|"]
    c = lambda r, k: (f"[{r[k]['p50_diff_ci_mm'][0]:+.1f}, {r[k]['p50_diff_ci_mm'][1]:+.1f}]"   # noqa: E731
                      if k in r else "-")
    for k, r in rep["rows"].items():
        L.append(f"| {k} | {r['p50_mm']:.1f} | {r['p90_mm']:.1f} | {c(r, 'vs_v3')} | "
                 f"{c(r, 'vs_constant_velocity')} |")
    if "belt_speed" in rep:
        L += ["", "Belt speed estimated directly from each day's tracks: "
              + ", ".join(f"{k} {x:.3f} m/s" for k, x in rep["belt_speed"].items()) + "."]
    L += ["", "**Predictions** (set before the runs):", ""] + [f"- {k}: **{'holds' if x else 'fails'}**"
                                                                 for k, x in v.items()]
    md.write_text("\n".join(L) + "\n")
    return v


def main() -> None:
    from .selfsup import PHYS_DEFAULT, fine_tune, from_sim
    from .sim import simulate
    from .train import train
    ap = argparse.ArgumentParser()
    ap.add_argument("takes")
    ap.add_argument("--object", choices=tuple(OBJECTS), default="eggs")
    ap.add_argument("--report", action="store_true", help="only write the table from the saved results")
    ap.add_argument("--vb-holdout", action="store_true",
                    help="the test day's belt speed from its first third of takes (by time), "
                         "every arm scored "
                         "on the rest; no training (constant velocity, v3, physics-given)")
    ap.add_argument("--publish", action="store_true", help="the table in docs/")
    a = ap.parse_args()
    if a.report:
        rep = json.loads((OUT / "results" / f"e4_{a.object}.json").read_text())
        md = (Path(__file__).resolve().parent.parent / "docs" if a.publish else OUT / "results") / \
            f"results_e4_{a.object}.md"
        print(report(rep, md), f"-> {md}")
        return
    root = Path(a.takes)
    cfg = OBJECTS[a.object]
    DAYS = cfg["days"]
    allowed = set((root / "logs" / cfg["list"]).read_text().split())
    results = OUT / "results" / f"e4_{a.object}.json"
    data = {k: load_day(root, d, allowed) for k, d in DAYS.items()}
    for k, (trs, _, args, names) in data.items():
        print(f"{k} ({DAYS[k]}): {len(names)} takes, {len(trs)} tracks, "
              f"{sum(len(t.frames) for t in trs)} observations, rails {args[1] * 1e3:.0f} mm", flush=True)
    tr_tracks, tr_frames, tr_args, _ = data["train"]
    te_tracks, te_frames, te_args, te_names = data["test"]
    held = None
    if a.vb_holdout:                           # the first third of the test day's takes, by time
        first = set(te_names[:len(te_names) // 3])
        held = [t for t in te_tracks if t.take in first]
        te_tracks = [t for t in te_tracks if t.take not in first]
        results = OUT / "results" / f"e4_{a.object}_vbheld.json"
        print(f"test-day belt speed from {len(first)} takes ({len(held)} tracks); "
              f"scored on {len(te_tracks)} tracks", flush=True)
    frames_of = {**tr_frames, **data["val"][1], **te_frames}

    def score(net, key="q_scale", grid=Q_SCALE_GRID, on_day=None):
        torch.set_grad_enabled(False)
        if on_day is not None:
            on_day("train")
        best, _ = tune(tr_tracks, frames_of, net, key, grid, *tr_args)
        if on_day is not None:
            on_day("test")
        errs = track_errors(te_tracks, frames_of, net, noise_kw(key, best), *te_args)
        return {**summary(errs), key: best, "errors": [e.tolist() for e in errs]}

    rep = {"object": a.object, "days": DAYS, "rows": {}}
    rep["rows"]["constant velocity"] = score(ConstantVelocity(), "sigma_a", SIGMA_A_GRID)
    v3 = load(str(CHECKPOINTS / "v3_s0.pt"), torch.device("cpu"))
    rep["rows"]["v3"] = score(v3)
    vb = {d: belt_speed(data[d][0], data[d][2][3]) for d in ("train", "test")}
    if held is not None:
        vb["test"] = belt_speed(held, te_args[3])
    rep["belt_speed"] = vb
    for seed in SEEDS:
        net = load(str(OUT / "models" / f"v3phys_s{seed}.pt"), torch.device("cpu"))

        def on_day(d, net=net):
            table = PHYS_DEFAULT.clone()
            table[0, 0], table[0, 1] = 0.981, vb[d] / 0.5
            net.phys_table, net.phys_group = table, torch.zeros(1, dtype=torch.long)
        rep["rows"][f"physics-given, belt estimated, s{seed}"] = score(net, on_day=on_day)
    if held is not None:                       # no training in this variant
        seeds_to_train = ()
    else:
        seeds_to_train = SEEDS
    obs = DayObs((tr_tracks, tr_frames, tr_args), data["val"][:3])
    mix = from_sim(simulate(2000, seed=0, world="v1"), noise=0.003, every=round(60 / tr_args[3]))
    for seed in seeds_to_train:
        torch.set_grad_enabled(True)
        net, _ = fine_tune(str(CHECKPOINTS / f"v3_s{seed}.pt"), obs.seqs, steps=2000, batch=64, lr=1e-4,
                           seed=seed,
                           tag=f"e4_{a.object}_anchored_s{seed}", validate=obs.validate, every=250, mix=mix,
                           mix_weight=1.0)
        rep["rows"][f"v3, data-anchored fine-tune, s{seed}"] = score(net)
        torch.set_grad_enabled(True)
        train(seed=seed, steps=6000, world="v1", n_train=500, eval_every=250, real_data=obs, sim_weight=0.0,
              real_weight=1.0, real_batch=64, tag=f"e4_{a.object}_self_s{seed}")
        rep["rows"][f"self-trained on the training day, s{seed}"] = score(
            load(str(OUT / "models" / f"e4_{a.object}_self_s{seed}.pt"), torch.device("cpu")))
        results.write_text(json.dumps(rep))
    ref, cv = [np.asarray(e) for e in rep["rows"]["v3"]["errors"]], \
        [np.asarray(e) for e in rep["rows"]["constant velocity"]["errors"]]
    for k, r in rep["rows"].items():
        e = [np.asarray(x) for x in r["errors"]]
        if k != "v3":
            r["vs_v3"] = paired_bootstrap(ref, e)
        if k != "constant velocity":
            r["vs_constant_velocity"] = paired_bootstrap(cv, e)
        print(f"{k:>42s}: p50 {r['p50_mm']:5.1f} p90 {r['p90_mm']:6.1f}"
              + (f" vs v3 {np.round(r['vs_v3']['p50_diff_ci_mm'], 1)}" if "vs_v3" in r else "")
              + (f" vs cv {np.round(r['vs_constant_velocity']['p50_diff_ci_mm'], 1)}"
                 if "vs_constant_velocity" in r else ""), flush=True)
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(rep))
    print(f"-> {results}")


if __name__ == "__main__":
    main()
