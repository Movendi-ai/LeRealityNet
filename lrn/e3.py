"""Experiment E3 (papers/self-training-physical-ai): continual self-training across sessions.

    python -m lrn.e3 chain --arm free --seed 0      # one arm's chain over the 8 sessions
    python -m lrn.e3 eval                           # every model of every chain -> out/results/e3.json
    python -m lrn.e3 report [--publish]

Eight new installations of E1's reality (complexity 3, strength 1; sessions 200-207) arrive one
after another. Each gives 300 observed trajectories to train on, 100 held-out observed trajectories
for early stopping (each candidate at its best noise scale) and 200 with truth for testing. Arms,
all starting from the twin (v3):

- frozen: the twin, never trained;
- free: after each session, the previous model fine-tuned on that session's observations;
- anchored: the same, with the twin's simulated observations mixed into every batch;
- reset: the twin fine-tuned on each session alone (no memory of earlier sessions).

Measured after session k, against the truth, each model's noise scale tuned on the evaluated
session's held-out observations: the same session (k), the next, unseen one (k + 1, forward
transfer), the earlier ones (backward transfer), and the standard synthetic benchmark (forgetting).

Decision rule (experiments/plan.md, set before the runs): a continual scheme works if (1) its
forward error on the next session beats the frozen twin's (paired interval below zero) from the
fourth session on, (2) its forward gain over the twin averaged over sessions 5-7 is larger than over
sessions 1-3, and (3) its standard synthetic score stays within 5 % of the twin's.
"""
from __future__ import annotations

import argparse
import json
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch

from . import e1, reality, sim
from .model import OUT, load
from .sim2real import matched_errors
from .tracklets import noise_kw

SESSIONS = tuple(range(200, 208))
N_OBS, N_VAL, N_TEST = 300, 100, 200
STRENGTH = 1.0
SEEDS = (0, 1)
ARMS = ("frozen", "free", "anchored", "reset")
STEPS = 1500
RESULTS = OUT / "results" / "e3.json"


@cache
def session(s: int) -> dict:
    """One installation's data: observations to train on, held-out observations, a test set with truth."""
    def sim_obs(n, base, obs_seed):
        return e1.observe(reality.simulate(n, e1.COMPLEXITY, s, seed=base + s, strength=STRENGTH),
                          seed=obs_seed + s)
    return {"fit": sim_obs(N_OBS, 1000, 11), "val": sim_obs(N_VAL, 2000, 12),
            "test": sim_obs(N_TEST, 3000, 13)}


class SessionObs:
    """A session as a self-supervised dataset (the RealData interface), with the fixed selection."""

    def __init__(self, s: int):
        d = session(s)
        self.seqs, self.val = d["fit"]["seqs"], d["val"]

    def validate(self, net) -> float:
        return min(float(np.nanmedian(matched_errors(net, self.val, noise_kw("q_scale", q), e1.SIGMA_R)))
                   for q in e1.Q_GRID) * 1e3


def model_path(arm: str, seed: int, k: int) -> Path:
    """The model after session k (index 0-7)."""
    if arm == "frozen":
        return Path("checkpoints/v3") / f"v3_s{seed}.pt"
    return OUT / "models" / f"e3_{arm}_s{seed}_k{k}.pt"


def chain(arm: str, seed: int, steps: int = STEPS) -> None:
    from .selfsup import fine_tune, from_sim
    twin = str(model_path("frozen", seed, 0))
    mix = (from_sim(sim.simulate(2000, seed=0, world="v1"), noise=0.003, every=2) if arm == "anchored"
           else None)
    prev = twin
    for k, s in enumerate(SESSIONS):
        out = model_path(arm, seed, k)
        if not out.exists():
            data = SessionObs(s)
            init = twin if arm == "reset" else prev
            fine_tune(init, data.seqs, steps=steps, batch=256, lr=3e-4, seed=seed + 100 * k,
                      tag=out.stem, validate=data.validate, every=max(1, steps // 6), mix=mix, mix_weight=1.0)
        prev = str(out)
        print(f"[e3 {arm} s{seed}] session {k} ({s}) -> {out}", flush=True)


def errors(net, d: dict) -> tuple[np.ndarray, int]:
    """Per-track median 0.5 s error against the truth (mm), the noise scale tuned on this session's
    held-out observations (d holds 'val' and 'test')."""
    q = min(e1.Q_GRID, key=lambda g: float(np.nanmedian(matched_errors(net, d["val"], noise_kw("q_scale", g),
                                                                        e1.SIGMA_R))))
    e = matched_errors(net, d["test"], noise_kw("q_scale", q), e1.SIGMA_R, against="truth")
    return np.nanmedian(e, axis=1) * 1e3, q


@lru_cache(maxsize=1)
def synthetic_set():
    from .data import EpisodeSet
    es = EpisodeSet(sim.simulate(2000, seed=2, world="v1"), torch.device("cpu"), noise_seed=202)
    return (es, *es.sample_index(20000, torch.Generator().manual_seed(2024)))


def evaluate_all() -> dict:
    from .sim2real import standard_score
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    torch.set_grad_enabled(False)
    for arm in ARMS:
        for seed in SEEDS:
            for k in range(len(SESSIONS)):
                key, path = f"{arm}_s{seed}_k{k}", model_path(arm, seed, k)
                if key in rep["rows"] or not path.exists():
                    continue
                net = load(str(path), torch.device("cpu"))
                row = {"arm": arm, "seed": seed, "k": k}
                d = session(SESSIONS[k])
                row["same"] = errors(net, {"val": d["val"], "test": d["test"]})[0].tolist()
                if k + 1 < len(SESSIONS):
                    n = session(SESSIONS[k + 1])
                    row["forward"] = errors(net, {"val": n["val"], "test": n["test"]})[0].tolist()
                row["backward"] = [errors(net, {"val": session(SESSIONS[j])["val"],
                                                "test": session(SESSIONS[j])["test"]})[0].tolist()
                                   for j in range(k)]
                row["synthetic_mm"] = standard_score(net, *synthetic_set())
                rep["rows"][key] = row
                fw = np.nanmedian(row.get("forward", [np.nan]))
                print(f"{key:>18s}: same {np.nanmedian(row['same']):5.1f} forward {fw:5.1f} "
                      f"synthetic {row['synthetic_mm']:5.1f}", flush=True)
                RESULTS.parent.mkdir(parents=True, exist_ok=True)
                RESULTS.write_text(json.dumps(rep))
    return rep


def paired(rep: dict, arm: str, k: int, which: str):
    """(median, low, high) of arm minus frozen, per track, mean over seeds, on session k's `which` set."""
    def per(a):
        rows = [rep["rows"].get(f"{a}_s{s}_k{k}") for s in SEEDS]
        if any(r is None or which not in r for r in rows):
            return None
        return np.mean([r[which] for r in rows], axis=0)
    x, y = per(arm), per("frozen")
    if x is None or y is None:
        return None
    d = (x - y)[np.isfinite(x - y)]
    rng = np.random.default_rng(0)
    b = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
    return float(np.median(d)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def report(rep: dict, md: Path, png: Path | None) -> dict:
    K = len(SESSIONS)
    L = ["# E3: continual self-training across sessions", "",
         "Generated by `python -m lrn.e3 report`. Eight installations of E1's reality (strength 1) "
         "in sequence, "
         "300 observed trajectories each. After session k: the arm minus the frozen twin, paired over tracks "
         "(mean of 2 seeds), median and 95 % bootstrap interval (mm; negative: better than the twin), on the "
         "next, unseen session (forward) and on the session itself (same); and the standard synthetic score "
         "(the twin's in the last column's header).", ""]
    tw = np.mean([rep["rows"][f"frozen_s{s}_k0"]["synthetic_mm"] for s in SEEDS])
    verdict = {}
    for arm in ("free", "anchored", "reset"):
        L += [f"**{arm}**", "", "| after session | forward (next session) | same session | "
              f"synthetic (twin {tw:.1f} mm) |", "|---|---|---|---|"]
        fw = {}
        syn = []
        for k in range(K):
            f, sm = paired(rep, arm, k, "forward"), paired(rep, arm, k, "same")
            rows = [rep["rows"].get(f"{arm}_s{s}_k{k}") for s in SEEDS]
            sy = np.mean([r["synthetic_mm"] for r in rows]) if all(rows) else np.nan
            syn.append(sy)
            if f is not None:
                fw[k] = f
            c = lambda d: "-" if d is None else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"   # noqa: E731
            L.append(f"| {k + 1} | {c(f)} | {c(sm)} | {sy:.1f} |")
        r1 = all(fw[k][2] < 0 for k in range(3, K - 1) if k in fw) and all(k in fw for k in range(3, K - 1))
        early = np.mean([fw[k][0] for k in range(0, 3) if k in fw]) if fw else np.nan
        late = np.mean([fw[k][0] for k in range(4, K - 1) if k in fw]) if fw else np.nan
        r2 = bool(late < early)
        r3 = bool(np.nanmax(syn) <= 1.05 * tw)
        verdict[arm] = {"forward_beats_twin_from_4": r1, "gain_grows": r2, "synthetic_within_5pc": r3}
        L += ["", f"Rule: (1) forward beats the twin from the fourth session: **{r1}**; "
              f"(2) forward gain larger "
              f"over sessions 5-7 ({late:+.1f} mm) than 1-3 ({early:+.1f} mm): **{r2}**; "
              f"(3) synthetic score within "
              f"5 % of the twin's (worst {np.nanmax(syn):.1f} mm): **{r3}**.", ""]
    md.write_text("\n".join(L) + "\n")
    if png is None:      # the table only: the figure needs the optional "plots" extra
        return verdict
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"free": "#d6602a", "anchored": "#8a4fbf", "reset": "#1f9e89"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for arm in ("free", "anchored", "reset"):
        ks = [k for k in range(K - 1) if paired(rep, arm, k, "forward")]
        axes[0].plot([k + 1 for k in ks], [paired(rep, arm, k, "forward")[0] for k in ks], marker="o",
                     color=col[arm], label=arm)
        ks = [k for k in range(K) if all(rep["rows"].get(f"{arm}_s{s}_k{k}") for s in SEEDS)]
        axes[1].plot([k + 1 for k in ks],
                     [np.mean([rep["rows"][f"{arm}_s{s}_k{k}"]["synthetic_mm"] for s in SEEDS])
                      for k in ks], marker="o", color=col[arm], label=arm)
    axes[0].axhline(0, color="#2a78d6", lw=1)
    axes[0].set_title("forward transfer: next session, vs the twin (mm)", fontsize=10)
    axes[1].axhline(tw, color="#2a78d6", lw=1, label="twin")
    axes[1].axhline(1.05 * tw, color="#2a78d6", lw=1, ls="--")
    axes[1].set_title("standard synthetic benchmark (mm)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("after session")
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chain", "eval", "report"))
    ap.add_argument("--arm", choices=ARMS[1:])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.cmd == "chain":
        chain(a.arm, a.seed, a.steps)
    elif a.cmd == "eval":
        evaluate_all()
    else:
        root = Path(__file__).resolve().parent.parent
        md = root / "docs" / "results_e3.md" if a.publish else OUT / "results" / "results_e3.md"
        png = root / "docs" / "img" / "e3.png" if a.publish else OUT / "results" / "e3.png"
        print(report(json.loads(RESULTS.read_text()), md, png), f"-> {md}, {png}")


if __name__ == "__main__":
    main()
