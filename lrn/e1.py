"""Experiment E1 (papers/self-training-physical-ai): when does a digital twin lose to self-training?

    python -m lrn.e1 queue                                # the training jobs, one command per line
    python -m lrn.e1 train --arm self --strength 1 --seed 0
    python -m lrn.e1 eval                                 # every trained model -> out/results/e1.json
    python -m lrn.e1 report [--publish]                   # the table and the figure

Reality is lrn.reality at complexity 3, swept over the strength of its hidden effects; the twin is
world v1 (lrn.sim), randomized. Four arms, one architecture (v3's):

- A, twin: v3 as it is, trained on world v1 with truth. Nothing to train.
- B, self: trained from scratch on reality's observations only (30 fps, the real rig's noise and
  drift, no truth), by the self-supervised likelihood of the observations (lrn.selfsup).
- C, anchored: v3 fine-tuned on reality's observations while still training on the twin's
  (simulated observations mixed into every batch), early-stopped on held-out observations.
- D, oracle: trained from scratch on reality with truth (the ceiling nobody has in practice).

Data: 4 training sessions (installations), 1,000 observed trajectories each. Models are chosen on
held-out observations of those sessions (never truth, except the oracle). Tests use ground truth:
held-out trajectories of the training sessions ("same system") and 4 sessions never seen ("new
system"). The score is the deployment's: the loop at 30 fps on noisy observations, the noise scale
tuned on held-out observations, the 0.5 s forecast compared with the true position.

Decision rules, fixed before the runs (experiments/plan.md, E1):
- at strength 0, A is at least as good as B;
- A's error grows faster with strength than B's, and B beats A somewhere in 0 < strength <= 1.5
  (the crossover); if it never does, the claim is not supported in this form;
- C is at least as good as the better of A and B at every strength, on the same system, and
  transfers to a new system at least as well as A.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import reality, sim
from .model import OUT, load
from .selfsup import Sequences, _fill
from .sim import Episodes, S
from .sim2real import matched_errors
from .tracklets import noise_kw

STRENGTHS = (0.0, 0.5, 1.0, 1.5)
COMPLEXITY = 3
TRAIN_SESSIONS = (0, 1, 2, 3)
NEW_SESSIONS = (100, 101, 102, 103)
N_TRAIN, N_VAL, N_TEST = 1000, 150, 300            # trajectories per session
SEEDS = (0, 1)
ARMS = ("twin", "self", "anchored", "oracle")
WHITE, DRIFT, TAU, SIGMA_R = 0.001, 0.004, 1.0, 0.01
RESULTS = OUT / "results" / "e1.json"
Q_GRID = (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256)     # wider than the real takes' grid: reality's effects
                                                      # can call for far more process noise


def concat(eps: list[Episodes]) -> Episodes:
    keys = ("pos", "contact", "scene", "kick_frame", "kick_dv", "yaw", "omega")
    return Episodes(**{k: np.concatenate([getattr(e, k) for e in eps]) for k in keys})


def world(sessions, n: int, strength: float, split: str) -> Episodes:
    """Reality's trajectories for these sessions; split picks the trajectories (disjoint seeds)."""
    base = {"train": 1000, "val": 2000, "test": 3000}[split]
    return concat([reality.simulate(n, COMPLEXITY, s, seed=base + s, strength=strength)
                   for s in sessions])


def geometry(scene: np.ndarray) -> np.ndarray:
    """The scene columns a model may read (the physics hidden)."""
    out = np.zeros_like(scene)
    for k in sim.GEOMETRY:
        out[:, S[k]] = scene[:, S[k]]
    return out


def observe(ep: Episodes, seed: int) -> dict:
    """The rig's view of reality: every other 60 Hz frame (30 fps), 1 mm white noise plus a slow drift
    (Ornstein-Uhlenbeck, 4 mm, 1 s). -> the loop's inputs at 30 fps (obs, truth, scene, sub) and the
    self-supervised sequences on the 60 Hz grid (seqs)."""
    rng = np.random.default_rng(seed)
    truth = ep.pos[:, ::2].astype(np.float32)
    a = np.exp(-1.0 / (30 * TAU))
    drift = np.empty_like(truth)
    drift[:, 0] = rng.normal(0, DRIFT, drift[:, 0].shape)
    for f in range(1, truth.shape[1]):
        drift[:, f] = a * drift[:, f - 1] + np.sqrt(1 - a * a) * rng.normal(0, DRIFT, drift[:, f].shape)
    obs = (truth + drift + rng.normal(0, WHITE, truth.shape)).astype(np.float32)
    scene = geometry(ep.scene).astype(np.float32)
    n, f60 = ep.pos.shape[:2]
    z = np.zeros((n, f60, 3), np.float32)
    seen = np.zeros(f60, bool)
    seen[::2] = True
    z[:, ::2] = obs
    z = _fill(z, seen)
    seqs = Sequences(torch.from_numpy(z), torch.full(z.shape, SIGMA_R ** 2),
                     torch.from_numpy(np.broadcast_to(seen, (n, f60)).copy()), torch.from_numpy(scene), 2)
    return {"obs": obs, "truth": truth, "scene": scene, "sub": 2, "seqs": seqs}


class RealityObs:
    """Reality's training sessions as a self-supervised dataset (the interface of tracklets.RealData):
    observation sequences to train on, and a validation score from held-out observations only."""

    def __init__(self, strength: float, q_scale: float = 4.0, budget: int = N_TRAIN, tune_q: bool = False,
                 sessions: tuple = TRAIN_SESSIONS, n_val: int = N_VAL):
        """budget: observed trajectories per training session (E1b sweeps it); the validation set
        does not change with it. tune_q: score each candidate at its best noise scale on the held-out
        observations (the E2 rerun's fixed selection), instead of at the fixed q_scale (E1, E1b, E2)."""
        self.strength, self.tune_q = strength, tune_q
        self.sessions = sessions
        self.fit = observe(world(sessions, budget, strength, "train"), seed=11)
        self.val = observe(world(sessions, n_val, strength, "val"), seed=12)
        self.fit["seqs"].group = torch.arange(len(sessions)).repeat_interleave(budget)   # E2b
        self.val_group = torch.arange(len(sessions)).repeat_interleave(n_val)
        self.seqs = self.fit["seqs"]
        self.q_scale = q_scale

    def __repr__(self) -> str:
        return (f"reality observations: strength {self.strength}, {len(self.sessions)} sessions, "
                f"{len(self.seqs)} trajectories")

    def validate(self, net) -> float:
        """The 0.5 s forecast p50 (mm) against held-out observations (no truth)."""
        if getattr(net, "h0_table", None) is not None:        # E2b: each track its installation's memory
            net.h0_group = self.val_group
        if getattr(net, "phys_table", None) is not None:      # E2c: its installation's identified physics
            net.phys_group = self.val_group
        qs = Q_GRID if self.tune_q else (self.q_scale,)
        return min(float(np.nanmedian(matched_errors(net, self.val, noise_kw("q_scale", q), SIGMA_R)))
                   for q in qs) * 1e3


def tag(arm: str, strength: float, seed: int, budget: int = N_TRAIN,
        n_sessions: int = len(TRAIN_SESSIONS)) -> str:
    """E1's names; a smaller observation budget (E1b) adds _b<budget>, more installations (E1d) _i<n>."""
    return (f"e1_{arm}_st{strength:g}_s{seed}" + ("" if budget == N_TRAIN else f"_b{budget}")
            + ("" if n_sessions == len(TRAIN_SESSIONS) else f"_i{n_sessions}"))


def model_path(arm: str, strength: float, seed: int, budget: int = N_TRAIN,
               n_sessions: int = len(TRAIN_SESSIONS)) -> Path:
    if arm == "twin":
        return Path("checkpoints/v3") / f"v3_s{seed}.pt"
    return OUT / "models" / f"{tag(arm, strength, seed, budget, n_sessions)}.pt"


def train_arm(arm: str, strength: float, seed: int, steps: int | None = None, budget: int = N_TRAIN,
              sessions: tuple = TRAIN_SESSIONS) -> Path:
    """steps: override the arm's number of steps (smoke tests); budget: observed trajectories per
    training session (E1b; E1d); sessions: the training installations (E1d: 16)."""
    from .train import train
    name = tag(arm, strength, seed, budget, len(sessions))
    ev = 500 if steps is None else max(1, steps // 2)
    n_val = N_VAL * len(TRAIN_SESSIONS) // len(sessions)          # the same validation total as E1
    if arm == "self":
        train(seed=seed, steps=steps or 10000, world="v1", n_train=500, eval_every=ev,
              real_data=RealityObs(strength, budget=budget, sessions=sessions, n_val=n_val), sim_weight=0.0,
              real_weight=1.0, real_batch=512, tag=name)
        return model_path(arm, strength, seed, budget, len(sessions))
    elif arm == "oracle":
        train(seed=seed, steps=steps or 10000, world="v1", eval_every=ev,
              train_episodes=world(sessions, budget, strength, "train"),
              val_episodes=world(sessions, n_val, strength, "val"), sensor="matched", tag=name)
        return model_path(arm, strength, seed, budget, len(sessions))
    elif arm == "anchored":
        from .selfsup import fine_tune, from_sim
        data = RealityObs(strength)
        mix = from_sim(sim.simulate(2000, seed=0, world="v1"), noise=0.003, every=2)
        fine_tune(str(model_path("twin", strength, seed)), data.seqs, steps=steps or 3000, batch=256, lr=3e-4,
                  seed=seed, tag=name, validate=data.validate, every=250 if steps is None else ev, mix=mix,
                  mix_weight=1.0)
    else:
        raise ValueError(f"nothing to train for arm {arm!r}")
    return model_path(arm, strength, seed)


def test_sets(strength: float) -> dict:
    return {"val": observe(world(TRAIN_SESSIONS, N_VAL, strength, "val"), seed=12),
            "same system": observe(world(TRAIN_SESSIONS, N_TEST, strength, "test"), seed=13),
            "new system": observe(world(NEW_SESSIONS, N_TEST, strength, "test"), seed=14)}


def evaluate(net, sets: dict) -> dict:
    """The noise scale tuned on held-out observations; then, on each test set, the 0.5 s forecast
    error against the truth (p50, p90) and against the observations (what a deployment can see)."""
    scores = {g: float(np.nanmedian(matched_errors(net, sets["val"], noise_kw("q_scale", g), SIGMA_R)))
              for g in Q_GRID}
    q = min(scores, key=scores.get)
    out = {"q_scale": q}
    for name in ("same system", "new system"):
        e = matched_errors(net, sets[name], noise_kw("q_scale", q), SIGMA_R, against="truth")
        o = matched_errors(net, sets[name], noise_kw("q_scale", q), SIGMA_R, against="obs")
        out[name] = {"truth_p50_mm": float(np.nanmedian(e)) * 1e3,
                     "truth_p90_mm": float(np.nanquantile(e, 0.9)) * 1e3,
                     "obs_p50_mm": float(np.nanmedian(o)) * 1e3,
                     "per_track_mm": (np.nanmedian(e, axis=1) * 1e3).tolist()}
    return out


def finished(arm: str, path: Path) -> bool:
    """A trained model is scored only once its run has ended: train() saves its best checkpoint as it
    goes and writes the report (.json) at the end; fine_tune() saves once, at the end."""
    if arm in ("self", "oracle"):
        return path.with_suffix(".json").exists()
    return path.exists()


def evaluate_all() -> dict:
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}}
    torch.set_grad_enabled(False)
    for st in STRENGTHS:
        sets = None
        for arm in ARMS:
            for seed in SEEDS:
                key, path = tag(arm, st, seed), model_path(arm, st, seed)
                if key in rep["rows"] or not finished(arm, path):
                    continue
                sets = sets or test_sets(st)
                rep["rows"][key] = {"arm": arm, "strength": st, "seed": seed,
                                    **evaluate(load(str(path), torch.device("cpu")), sets)}
                r = rep["rows"][key]
                print(f"{key:>28s}: same {r['same system']['truth_p50_mm']:6.1f} mm, "
                      f"new {r['new system']['truth_p50_mm']:6.1f} mm (q {r['q_scale']})", flush=True)
                RESULTS.parent.mkdir(parents=True, exist_ok=True)
                RESULTS.write_text(json.dumps(rep))
    return rep


def queue() -> list[str]:
    """Every training job not done yet (the longest first)."""
    jobs = []
    for arm in ("oracle", "self", "anchored"):
        for st in STRENGTHS:
            for seed in SEEDS:
                if not finished(arm, model_path(arm, st, seed)):
                    jobs.append(f"python -m lrn.e1 train --arm {arm} --strength {st:g} --seed {seed}")
    return jobs


def summary(rep: dict) -> dict:
    """Per arm and strength: the mean over seeds of each test set's truth p50."""
    out = {}
    for r in rep["rows"].values():
        d = out.setdefault(r["arm"], {}).setdefault(r["strength"], {"same": [], "new": []})
        d["same"].append(r["same system"]["truth_p50_mm"])
        d["new"].append(r["new system"]["truth_p50_mm"])
    return out


def paired(rep: dict, arm: str, ref: str, strength: float, test: str, n: int = 2000):
    """(median, low, high) of the per-track difference arm - ref (mean over seeds), bootstrap over
    tracks; the same trajectories are scored for every arm at a given strength."""
    def per(a):
        rows = [rep["rows"].get(tag(a, strength, s)) for s in SEEDS]
        if any(r is None for r in rows):
            return None
        return np.mean([r[test]["per_track_mm"] for r in rows], axis=0)
    x, y = per(arm), per(ref)
    if x is None or y is None:
        return None
    d = (x - y)[np.isfinite(x - y)]
    rng = np.random.default_rng(0)
    boots = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(n)]
    return float(np.median(d)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def report(rep: dict, md: Path, png: Path | None) -> None:
    sm = summary(rep)
    L = ["# E1: when does a digital twin lose to self-training?", "",
         "Generated by `python -m lrn.e1 report` (see the module for the design and the decision rules). "
         "Reality: `lrn.reality`, complexity 3, at each strength of its hidden effects. 0.5 s forecast "
         "median error against the truth, in mm, in the loop at 30 fps on noisy observations; the mean "
         "over seeds (the seeds' range in brackets).", "",
         "| strength | " + " | ".join(f"{a}: same system" for a in ARMS) + " | "
         + " | ".join(f"{a}: new system" for a in ARMS) + " |",
         "|---|" + "---|" * (2 * len(ARMS))]
    fmt = lambda xs: f"{np.mean(xs):.1f} [{min(xs):.1f}-{max(xs):.1f}]" if xs else "-"   # noqa: E731
    for st in STRENGTHS:
        cells = [fmt(sm.get(a, {}).get(st, {}).get(k, [])) for k in ("same", "new") for a in ARMS]
        L.append(f"| {st:g} | " + " | ".join(cells) + " |")
    L += ["", "**Against the twin** (paired over the same test trajectories: each arm's per-track median "
          "minus the twin's, mean over seeds; the median over tracks and its 95 % bootstrap interval, mm; "
          "negative: better than the twin):", "",
          "| strength | self: same system | anchored: same system | self: new system | "
          "anchored: new system |",
          "|---|---|---|---|---|"]
    for st in STRENGTHS:
        cells = []
        for k in ("same system", "new system"):
            for a in ("self", "anchored"):
                d = paired(rep, a, "twin", st, k)
                cells.append("-" if d is None else f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")
        L.append(f"| {st:g} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    md.write_text("\n".join(L) + "\n")
    if png is None:      # the table only: the figure needs the optional "plots" extra
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"twin": "#2a78d6", "self": "#d6602a", "anchored": "#8a4fbf", "oracle": "0.35"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, k, title in ((axes[0], "same", "the system it trained on"), (axes[1], "new", "a new system")):
        for a in ARMS:
            xs = [st for st in STRENGTHS if sm.get(a, {}).get(st)]
            if xs:
                ax.plot(xs, [np.mean(sm[a][st][k]) for st in xs], marker="o", color=col[a], label=a,
                        linestyle="--" if a == "oracle" else "-")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("strength of the effects the twin does not model")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("0.5 s forecast error vs truth, p50 (mm)")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)


# E1d: diversity against labels (papers/self-training-physical-ai/experiments/plan.md)
E1D_SESSIONS = tuple(range(16))
E1D_BUDGET, E1D_TEST, E1D_STRENGTH = 250, 75, 1.0
E1D_RESULTS = OUT / "results" / "e1d.json"


def e1d_queue() -> list[str]:
    return [f"python -m lrn.e1 train --arm {a} --strength {E1D_STRENGTH:g} --seed {s} --budget {E1D_BUDGET} "
            f"--sessions {len(E1D_SESSIONS)}" for a in ("oracle", "self") for s in SEEDS
            if not finished(a, model_path(a, E1D_STRENGTH, s, E1D_BUDGET, len(E1D_SESSIONS)))]


def e1d_eval() -> dict:
    """The 16-installation models on E1's new-system test set (identical to E1's, so paired with the
    4-installation models) and on held-out trajectories of their own installations."""
    rep = json.loads(E1D_RESULTS.read_text()) if E1D_RESULTS.exists() else {"rows": {}}
    e1rows = json.loads(RESULTS.read_text())["rows"]
    torch.set_grad_enabled(False)
    n = len(E1D_SESSIONS)
    sets = {"val": observe(world(E1D_SESSIONS, N_VAL * len(TRAIN_SESSIONS) // n, E1D_STRENGTH, "val"),
                           seed=12),
            "same system": observe(world(E1D_SESSIONS, E1D_TEST, E1D_STRENGTH, "test"), seed=13),
            "new system": observe(world(NEW_SESSIONS, N_TEST, E1D_STRENGTH, "test"), seed=14)}
    for arm in ("self", "oracle"):
        for seed in SEEDS:
            rep["rows"][tag(arm, E1D_STRENGTH, seed)] = e1rows[tag(arm, E1D_STRENGTH, seed)]
            k, path = (tag(arm, E1D_STRENGTH, seed, E1D_BUDGET, n),
                       model_path(arm, E1D_STRENGTH, seed, E1D_BUDGET, n))
            if k in rep["rows"] or not finished(arm, path):
                continue
            rep["rows"][k] = evaluate(load(str(path), torch.device("cpu")), sets)
            print(f"{k:>34s}: same {rep['rows'][k]['same system']['truth_p50_mm']:5.1f} "
                  f"new {rep['rows'][k]['new system']['truth_p50_mm']:5.1f}", flush=True)
            E1D_RESULTS.write_text(json.dumps(rep))
    for seed in SEEDS:
        rep["rows"][tag("twin", E1D_STRENGTH, seed)] = e1rows[tag("twin", E1D_STRENGTH, seed)]
    E1D_RESULTS.write_text(json.dumps(rep))
    return rep


# E1c: runtime surprise calibration (no training)
GATE_99 = 11.345                                   # chi-square, 3 degrees of freedom, 99 %
E1C_RESULTS = OUT / "results" / "e1c.json"


def nis_values(net, d: dict, q: float) -> np.ndarray:
    """The loop's normalized innovation squared on every observed frame after settling (the runtime
    surprise signal), all tracks at once, at noise scale q."""
    from .loop import Tracker
    from .predict import T
    z = torch.from_numpy(d["obs"])
    B, F, _ = z.shape
    sub = d.get("sub", 2)
    R = torch.full((B, 3), SIGMA_R ** 2)
    trk = Tracker(net, z[:, :1].expand(B, T, 3).clone(), torch.from_numpy(d["scene"]),
                  **noise_kw("q_scale", q))
    trk.reset(torch.arange(B), z[:, 0], R)
    seen = torch.ones(B, dtype=torch.bool)
    out = []
    with torch.no_grad():
        for f in range(1, F):
            for k in range(sub):
                trk.predict()
                if k < sub - 1:
                    trk.correct(trk.p, ~seen)
            if f * sub >= 20:
                out.append(trk.nis(z[:, f], R).numpy())
            trk.correct(z[:, f], seen, R)
    return np.concatenate(out)


def calibration() -> dict:
    """For every E1 model, at the noise scale E1 tuned for it: the share of NIS above the 99 % gate and
    the median NIS, on the same and on new systems."""
    rep = json.loads(RESULTS.read_text())
    out = {}
    torch.set_grad_enabled(False)
    for st in STRENGTHS:
        sets = test_sets(st)
        for arm in ARMS:
            for seed in SEEDS:
                k = tag(arm, st, seed)
                row = rep["rows"][k]
                net = load(str(model_path(arm, st, seed)), torch.device("cpu"))
                out[k] = {"arm": arm, "strength": st, "seed": seed, "q_scale": row["q_scale"]}
                for name in ("same system", "new system"):
                    v = nis_values(net, sets[name], row["q_scale"])
                    out[k][name] = {"over_gate": float((v > GATE_99).mean()), "median": float(np.median(v))}
                print(f"{k:>28s}: over gate same {out[k]['same system']['over_gate']:.3f} "
                      f"new {out[k]['new system']['over_gate']:.3f}", flush=True)
    E1C_RESULTS.write_text(json.dumps(out))
    return out


# E1b: the observation budget (papers/self-training-physical-ai/experiments/plan.md)
E1B_BUDGETS = (30, 100, 300, 1000)
E1B_STRENGTHS = (0.0, 1.5)
E1B_RESULTS = OUT / "results" / "e1b.json"


def e1b_queue() -> list[str]:
    return [f"python -m lrn.e1 train --arm self --strength {st:g} --seed {seed} --budget {b}"
            for b in E1B_BUDGETS if b != N_TRAIN for st in E1B_STRENGTHS for seed in SEEDS
            if not finished("self", model_path("self", st, seed, b))]


def e1b_eval() -> dict:
    """Every E1b model (and E1's budget-1000 self and twin rows, re-used from e1.json) on E1's test
    sets."""
    e1 = json.loads(RESULTS.read_text())
    rep = json.loads(E1B_RESULTS.read_text()) if E1B_RESULTS.exists() else {"rows": {}}
    torch.set_grad_enabled(False)
    for st in E1B_STRENGTHS:
        for seed in SEEDS:
            for arm in ("twin", "self"):
                k = tag(arm, st, seed)
                rep["rows"][k] = {**e1["rows"][k], "budget": N_TRAIN if arm == "self" else None}
        sets = None
        for b in E1B_BUDGETS:
            for seed in SEEDS:
                k, path = tag("self", st, seed, b), model_path("self", st, seed, b)
                if k in rep["rows"] or not finished("self", path):
                    continue
                sets = sets or test_sets(st)
                rep["rows"][k] = {"arm": "self", "strength": st, "seed": seed, "budget": b,
                                  **evaluate(load(str(path), torch.device("cpu")), sets)}
                print(f"{k:>32s}: same {rep['rows'][k]['same system']['truth_p50_mm']:6.1f} mm", flush=True)
                E1B_RESULTS.write_text(json.dumps(rep))
    E1B_RESULTS.write_text(json.dumps(rep))
    return rep


def e1b_paired(rep: dict, st: float, b: int):
    """Self at budget b minus the twin, same system: (median, low, high) over tracks, mean of seeds."""
    rows_s = [rep["rows"].get(tag("self", st, s, b)) for s in SEEDS]
    rows_t = [rep["rows"].get(tag("twin", st, s)) for s in SEEDS]
    if any(r is None for r in rows_s + rows_t):
        return None
    x = np.mean([r["same system"]["per_track_mm"] for r in rows_s], axis=0)
    y = np.mean([r["same system"]["per_track_mm"] for r in rows_t], axis=0)
    d = (x - y)[np.isfinite(x - y)]
    rng = np.random.default_rng(0)
    boots = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
    return float(np.median(d)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def e1b_report(rep: dict, md: Path, png: Path | None) -> dict:
    """The table, the decision rule's verdict and the figure."""
    mean = lambda arm, st, b=N_TRAIN: float(np.mean([rep["rows"][tag(arm, st, s, b)]["same system"]  # noqa: E731
                                                     ["truth_p50_mm"] for s in SEEDS]))
    L = ["# E1b: how much observation does self-training need?", "",
         "Generated by `python -m lrn.e1 e1b-report`. The self-trained arm of E1 with the observation budget "
         "per installation swept (4 installations), at strengths 0 and 1.5; E1's test sets (the same "
         "system); 0.5 s forecast median error against the truth, mean of 2 seeds (mm). The difference "
         "is self minus the twin, paired over tracks, with its 95 % bootstrap interval (negative: "
         "self-training is better).", "",
         "| strength | twin | " + " | ".join(f"self, {b} per installation" for b in E1B_BUDGETS) + " |",
         "|---|---|" + "---|" * len(E1B_BUDGETS)]
    verdict = {}
    for st in E1B_STRENGTHS:
        cells = []
        cross = None
        for b in E1B_BUDGETS:
            d = e1b_paired(rep, st, b)
            if d is None:
                cells.append("-")
                continue
            cells.append(f"{mean('self', st, b):.1f} ({d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}])")
            if cross is None and d[2] < 0:
                cross = b
        verdict[st] = cross
        L.append(f"| {st:g} | {mean('twin', st):.1f} | " + " | ".join(cells) + " |")
    lo = E1B_BUDGETS[0]                        # the twin wins at the smallest budget: interval above zero
    part1 = all(verdict[st] is not None and (e1b_paired(rep, st, lo) or (0, 0, 0))[1] > 0
                for st in E1B_STRENGTHS)
    part2 = (verdict[E1B_STRENGTHS[1]] is not None and verdict[E1B_STRENGTHS[0]] is not None
             and verdict[E1B_STRENGTHS[1]] < verdict[E1B_STRENGTHS[0]])
    L += ["", "**Decision rule** (set before the runs; both halves must hold):", "",
          f"- crossover budget (the smallest budget where self-training is better with the interval below "
          f"zero): strength 0: {verdict[0.0]}, strength 1.5: {verdict[1.5]} trajectories per installation;",
          f"- 1. the twin wins at small budgets and self-training takes over: "
          f"**{'holds' if part1 else 'fails'}**;",
          f"- 2. the crossover budget is smaller at strength 1.5 than at 0: "
          f"**{'holds' if part2 else 'fails'}**."]
    md.write_text("\n".join(L) + "\n")
    if png is None:      # the table only: the figure needs the optional "plots" extra
        return {"crossover": verdict, "part1": part1, "part2": part2}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, st in zip(axes, E1B_STRENGTHS, strict=True):
        bs = [b for b in E1B_BUDGETS if e1b_paired(rep, st, b) is not None]
        ax.plot(bs, [mean("self", st, b) for b in bs], marker="o", color="#d6602a", label="self-trained")
        ax.axhline(mean("twin", st), color="#2a78d6", label="twin")
        ax.set_xscale("log")
        ax.set_xlabel("observed trajectories per installation")
        ax.set_title(f"strength {st:g}", fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("0.5 s forecast error vs truth, p50 (mm), same system")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    return {"crossover": verdict, "part1": part1, "part2": part2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("queue", "train", "eval", "report", "e1b-queue", "e1b-eval", "e1b-report",
                                    "calibration", "e1d-queue", "e1d-eval"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--strength", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--steps", type=int, help="override the arm's steps (smoke tests)")
    ap.add_argument("--budget", type=int, default=N_TRAIN,
                    help="observed trajectories per session (E1b, E1d)")
    ap.add_argument("--sessions", type=int, default=len(TRAIN_SESSIONS), help="training installations (E1d)")
    a = ap.parse_args()
    if a.cmd == "queue":
        print("\n".join(queue()))
    elif a.cmd == "train":
        print(f"-> {train_arm(a.arm, a.strength, a.seed, a.steps, a.budget, tuple(range(a.sessions)))}")
    elif a.cmd == "e1d-queue":
        print("\n".join(e1d_queue()))
    elif a.cmd == "e1d-eval":
        e1d_eval()
    elif a.cmd == "calibration":
        calibration()
    elif a.cmd == "e1b-queue":
        print("\n".join(e1b_queue()))
    elif a.cmd == "e1b-eval":
        e1b_eval()
    elif a.cmd == "e1b-report":
        root = Path(__file__).resolve().parent.parent
        rep = json.loads(E1B_RESULTS.read_text())
        md = root / "docs" / "results_e1b.md" if a.publish else OUT / "results" / "results_e1b.md"
        png = root / "docs" / "img" / "e1b.png" if a.publish else OUT / "results" / "e1b.png"
        print(e1b_report(rep, md, png), f"-> {md}, {png}")
    elif a.cmd == "eval":
        evaluate_all()
    else:
        rep = json.loads(RESULTS.read_text())
        root = Path(__file__).resolve().parent.parent
        md = root / "docs" / "results_e1.md" if a.publish else OUT / "results" / "results_e1.md"
        png = root / "docs" / "img" / "e1.png" if a.publish else OUT / "results" / "e1.png"
        report(rep, md, png)
        print(f"-> {md}, {png}")


if __name__ == "__main__":
    main()
