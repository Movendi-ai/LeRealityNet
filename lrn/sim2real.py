"""Does synthetic validation predict real performance? Every process model scored three ways:

    python -m lrn.sim2real TAKES [--models CKPTS...]      # -> out/results/sim2real.json, a table

1. **Standard synthetic benchmark** (lrn.gate): open loop, 60 Hz, ground truth; the 0.5 s forecast's
   median error on world v1 (and v0) test trajectories.
2. **Protocol-matched synthetic benchmark**: simulated spheres rolling between guide rails (world v1),
   seen the way the real rig sees them: 30 fps, a centroid with 1 mm white noise plus a slow drift
   (an Ornstein-Uhlenbeck process, 4 mm, 1 s: the statistics measured on the real centroid,
   docs/design.md), the filter assuming a 10 mm measurement std as on real takes, and every model's
   noise scale tuned on a separate simulated set. Scored like the real test: from every settled
   frame, the loop's 0.5 s forecast against the observation that then arrives (no ground truth).
3. **Real**: the held-out real test takes (lrn.tracklets: fixed split, benchmark linking, the noise
   scale tuned on the training takes), and the out-of-session take if given.

The question is which synthetic score ranks the models the way the real test does (Spearman's rank
correlation over models, with a bootstrap interval over models).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import sim
from .data import EpisodeSet
from .loop import Tracker
from .model import OUT, load
from .predict import ConstantVelocity, T
from .take import CENTROID_SIGMA, _clone
from .tracklets import Q_SCALE_GRID, SIGMA_A_GRID, noise_kw

FPS = 30
SUB = 2                        # model steps per camera frame (60 Hz model, 30 fps camera)
WINDOW = (60, 180)             # model frames used: the body has landed and rolls
WHITE, DRIFT, TAU = 0.001, 0.004, 1.0     # m, m, s: the matched sensor


def matched_set(n: int, seed: int, sub: int = SUB, white: float = WHITE, drift_std: float = DRIFT,
                physics: tuple = ()) -> dict:
    """Simulated spheres between rails that stay on the belt through WINDOW, observed at 60 / sub
    Hz by a sensor with white noise and an Ornstein-Uhlenbeck drift (defaults: the matched sensor,
    30 fps); physics: hidden columns kept in the scene (E5: "e", for a hybrid given the true
    restitution). -> truth (B, F, 3), observations (B, F, 3), scenes (B, n_scene), sub."""
    ep = sim.simulate(n, seed=seed, world="v1")
    S = sim.S
    sc = ep.scene
    pos = ep.pos[:, WINDOW[0]:WINDOW[1]:sub]
    r = sc[:, S["hx"]]
    on_belt = ((np.abs(pos[:, :, 2] - r[:, None]) < 0.01).all(1)
               & (pos[:, :, 0] < sc[:, None, S["x_end"]]).all(1))
    keep = (sc[:, S["shape"]] == 1) & (sc[:, S["rail_w"]] > 0) & on_belt
    pos = pos[keep]
    rng = np.random.default_rng(seed + 77)
    a = np.exp(-1.0 / (60 / sub * TAU))
    drift = np.zeros_like(pos)
    drift[:, 0] = rng.normal(0, drift_std, pos[:, 0].shape)
    for f in range(1, pos.shape[1]):
        drift[:, f] = a * drift[:, f - 1] + np.sqrt(1 - a * a) * rng.normal(0, drift_std, pos[:, f].shape)
    obs = pos + drift + rng.normal(0, white, pos.shape)
    scene = np.zeros_like(sc[keep])                            # the geometry only: physics hidden
    for k in ("x_end", "z_floor", "hx", "hy", "hz", "shape", "rail_w", "rail_h") + tuple(physics):
        scene[:, S[k]] = sc[keep, S[k]]
    return {"truth": pos.astype(np.float32), "obs": obs.astype(np.float32), "scene": scene, "sub": sub}


def matched_errors(pred, d: dict, kw: dict, sigma_obs: float = CENTROID_SIGMA,
                   against: str = "obs") -> np.ndarray:
    """All tracks at once: per track (row), the 0.5 s forecast errors (m) against the observation
    (or the truth), from every frame after 10 settling frames (NaN where there is none later)."""
    z = torch.from_numpy(d["obs"])
    ref = torch.from_numpy(d[against])
    sub = d.get("sub", SUB)
    horizon = 30 // sub
    B, F, _ = z.shape
    R = torch.full((B, 3), sigma_obs ** 2)
    rows = torch.arange(B)
    trk = Tracker(pred, z[:, :1].expand(B, T, 3).clone(), torch.from_numpy(d["scene"]), **kw)
    trk.reset(rows, z[:, 0], R)
    seen = torch.ones(B, dtype=torch.bool)
    err = np.full((B, F), np.nan, np.float32)
    with torch.no_grad():
        for f in range(1, F):
            for k in range(sub):
                trk.predict()
                if k < sub - 1:
                    trk.correct(trk.p, ~seen)
            trk.correct(z[:, f], seen, R)
            if f * sub >= 20 and f + horizon < F:
                c = _clone(trk)
                for _ in range(horizon * sub):
                    c.predict()
                    c.correct(c.p, ~seen)
                err[:, f] = (c.p - ref[:, f + horizon]).norm(dim=-1).numpy()
    return err


def open_loop_errors(pred, d: dict) -> np.ndarray:
    """The standard protocol on the matched scenes: open-loop 0.5 s rollouts from T noisy (ideal
    sensor) frames at 60 Hz, scored against the truth. d must be a 60 Hz set (sub 1)."""
    from .predict import SIGMA_OBS, rollout
    truth = torch.from_numpy(d["truth"])
    B, F, _ = truth.shape
    g = torch.Generator().manual_seed(5)
    errs = []
    with torch.no_grad():
        for t in range(T - 1, F - 31, 6):
            hist = truth[:, t - T + 1:t + 1] + torch.randn(B, T, 3, generator=g) * SIGMA_OBS
            mean, _ = rollout(pred, hist, torch.from_numpy(d["scene"]), 30)
            errs.append((mean[:, -1] - truth[:, t + 30]).norm(dim=-1).numpy())
    return np.stack(errs, 1)


def variant_score(pred, name: str, sets: dict) -> float:
    """One ingredient of the matched protocol at a time (RQ2): -> the test p50 (mm), the noise scale
    tuned on the variant's tuning set."""
    from .predict import SIGMA_OBS
    tune_d, test_d = sets[VARIANTS[name]["set"]]
    if VARIANTS[name].get("open_loop"):
        return float(np.nanmedian(open_loop_errors(pred, test_d))) * 1e3
    so = VARIANTS[name].get("sigma_obs", CENTROID_SIGMA)
    so = SIGMA_OBS if so == "ideal" else so
    against = VARIANTS[name].get("against", "obs")
    cv = isinstance(pred, ConstantVelocity)
    key, grid = ("sigma_a", SIGMA_A_GRID) if cv else ("q_scale", Q_SCALE_GRID)
    sc = {g: float(np.nanmedian(matched_errors(pred, tune_d, noise_kw(key, g), so, against))) for g in grid}
    best = min(sc, key=sc.get)
    return float(np.nanmedian(matched_errors(pred, test_d, noise_kw(key, best), so, against))) * 1e3


# sets: (sub, white, drift); the matched protocol is "full"
VARIANT_SETS = {"ideal60": (1, 0.003, 0.0), "ideal30": (2, 0.003, 0.0), "drift60": (1, WHITE, DRIFT),
                "drift30": (2, WHITE, DRIFT)}
STANDARD_CUTS = ("standard: spheres only", "standard: belt regime only")
VARIANTS = {
    "scenes only (open loop, 60 Hz, truth)": {"set": "ideal60", "open_loop": True},
    "+ loop (60 Hz, ideal sensor, truth)": {"set": "ideal60", "sigma_obs": "ideal", "against": "truth"},
    "+ loop, scored on observations": {"set": "ideal60", "sigma_obs": "ideal"},
    "+ 30 fps (ideal sensor)": {"set": "ideal30", "sigma_obs": "ideal"},
    "+ drift sensor (60 Hz)": {"set": "drift60"},
    "full matched (30 fps, drift)": {"set": "drift30"},
    "full matched, scored on truth": {"set": "drift30", "against": "truth"},
}


def ablation(rep: dict, out: Path) -> None:
    """RQ2: each variant's score for every model in the report, and its rank correlation with the
    real test."""
    from .gate import evaluate
    sets = {k: (matched_set(3000, 7, *v), matched_set(6000, 8, *v)) for k, v in VARIANT_SETS.items()}
    ep = sim.simulate(2000, seed=2, world="v1")
    es = EpisodeSet(ep, torch.device("cpu"), noise_seed=202)
    traj, t = es.sample_index(20000, torch.Generator().manual_seed(2024))
    sph = torch.from_numpy(ep.scene[:, sim.S["shape"]] == 1)[traj]
    abl = rep.setdefault("ablation", {})
    for name in rep["rows"]:
        todo = [v for v in list(VARIANTS) + list(STANDARD_CUTS) if v not in abl.get(name, {})]
        if not todo:
            continue
        pred = (ConstantVelocity() if name == "constant velocity"
                else load(model_path(name), torch.device("cpu")))
        row = abl.setdefault(name, {})
        for v in todo:
            if v == "standard: spheres only":
                row[v] = evaluate(pred, es, traj[sph], t[sph])["h30"]["all"]["p50_mm"]
            elif v == "standard: belt regime only":
                row[v] = evaluate(pred, es, traj, t)["h30"]["belt"]["p50_mm"]
            else:
                row[v] = variant_score(pred, v, sets)
        print(name, {k: round(x, 1) for k, x in row.items()}, flush=True)
        out.write_text(json.dumps(rep))
    real = {n: r["real_p50_mm"] for n, r in rep["rows"].items()}
    rep["ablation_rho"] = {}
    for v in list(STANDARD_CUTS) + list(VARIANTS):
        ns = [n for n in abl if n in real]
        rep["ablation_rho"][v] = spearman([abl[n][v] for n in ns], [real[n] for n in ns])
        print(f"{v:>42s}: rho {rep['ablation_rho'][v]:+.2f}", flush=True)
    out.write_text(json.dumps(rep))


def model_path(name: str) -> str:
    folder, stem = name.split("/")
    return f"out/models/{stem}.pt" if folder == "models" else f"checkpoints/{folder}/{stem}.pt"


def matched_score(pred, tune_set: dict, test_set: dict) -> dict:
    cv = isinstance(pred, ConstantVelocity)
    key = "sigma_a" if cv else "q_scale"
    grid = SIGMA_A_GRID if cv else Q_SCALE_GRID
    scores = {g: float(np.nanmedian(matched_errors(pred, tune_set, noise_kw(key, g)))) * 1e3 for g in grid}
    best = min(scores, key=scores.get)
    e = matched_errors(pred, test_set, noise_kw(key, best))
    return {"p50_mm": float(np.nanmedian(e)) * 1e3, "p90_mm": float(np.nanquantile(e, 0.9)) * 1e3,
            "tuned": {key: best}, "tracks": int(len(e))}


def standard_score(pred, es: EpisodeSet, traj, t) -> float:
    from .gate import evaluate
    return evaluate(pred, es, traj, t)["h30"]["all"]["p50_mm"]


def real_score(pred, rd: dict) -> dict:
    from .tracklets import summary, track_errors, tune
    cv = isinstance(pred, ConstantVelocity)
    key = "sigma_a" if cv else "q_scale"
    best, _ = tune(rd["train"], rd["frames_of"], pred, key, SIGMA_A_GRID if cv else Q_SCALE_GRID, *rd["args"])
    errs = track_errors(rd["test"], rd["frames_of"], pred, noise_kw(key, best), *rd["args"])
    out = {**summary(errs), "tuned": {key: best}, "errors": [e.tolist() for e in errs]}
    for name, (tracks, args) in rd.get("extra", {}).items():
        out[name] = summary(track_errors(tracks, rd["frames_of"], pred, noise_kw(key, best), *args))
    return out


def real_data(takes: str, extra: list[str]) -> dict:
    from .take import Take
    from .tracklets import extract, split
    root = Path(takes)
    names = sorted(d.name for d in root.iterdir() if (d / "index.json").exists())
    train, test = split(names)
    frames_of, tracks = {}, {}
    for n in names:
        tk = Take(root / n)
        frames_of[n] = len(tk)
        tracks[n] = extract(tk, n)
        if n == names[0]:
            args = (1.0, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
    rd = {"train": [t for n in train for t in tracks[n]], "test": [t for n in test for t in tracks[n]],
          "frames_of": frames_of, "args": args, "extra": {}}
    for p in extra:
        tk = Take(p)
        frames_of[Path(p).name] = len(tk)
        rd["extra"][Path(p).name] = (extract(tk, Path(p).name),
                                     (1.0, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps))
    return rd


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def no_real(n: str, r: dict | None = None) -> bool:
    """A model that never trained on real takes (the population a synthetic benchmark can judge)."""
    arm = arm_of(n)
    if arm == "other":
        raise ValueError(f"no arm for model {n!r}: add it to ARMS")
    return ARMS_BY_NAME[arm] in ("baseline", "sim")


SUBSETS = {                                     # all within the models not trained on real data
    "not trained on real data": lambda n, r: no_real(n),
    "without the baseline and diverged models": lambda n, r: no_real(n) and n != "constant velocity"
                                                              and r["standard_v1_mm"] < 30,
    "simulation-trained, world v1 only": lambda n, r: no_real(n) and arm_of(n).startswith("sim v1"),
}


def family(n: str) -> str:
    return n.split("/")[0] if n.split("/")[0] in ("v1", "v1.1", "v2", "v2.1") else arm_of(n)


def correlations(rows: dict, real_key: str = "real_p50_mm", keep=None) -> dict:
    """Spearman's rho of each synthetic score against the real one, with a 95 % bootstrap interval
    over models; keep(name, row): the models included."""
    names, seen = [], set()
    for n in rows:                              # exact duplicates (early stopping kept the start) count once
        sig = (rows[n].get(real_key), rows[n].get("standard_v1_mm"))
        if real_key in rows[n] and (keep is None or keep(n, rows[n])) and sig not in seen:
            names.append(n)
            seen.add(sig)
    out = {}
    for k in ("standard_v1_mm", "standard_v0_mm", "matched_p50_mm"):
        ns = [n for n in names if k in rows[n]]
        a = np.array([rows[n][k] for n in ns])
        b = np.array([rows[n][real_key] for n in ns])
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(2000):
            i = rng.choice(len(ns), len(ns))
            if len(set(i)) > 2:
                boots.append(spearman(a[i], b[i]))
        out[k] = {"rho": spearman(a, b), "ci": [float(np.nanquantile(boots, 0.025)),
                                                 float(np.nanquantile(boots, 0.975))], "models": len(ns)}
    out["_names"] = names
    return out


ARMS = [("constant velocity", "baseline", lambda n: n == "constant velocity"),
        ("sim v0 (v1-v2.1)", "sim", lambda n: n.split("/")[0] in ("v1", "v1.1", "v2", "v2.1")),
        ("sim v1, shape-blind", "sim", lambda n: "shape_blind" in n),
        ("sim v1 (v3)", "sim", lambda n: n.startswith("v3/v3_s")),
        ("sim v1, 4k trajectories", "sim", lambda n: "sim4k" in n),
        ("sim v1, 1k trajectories", "sim", lambda n: "sim1k" in n),
        ("sim v1, matched sensor", "sim", lambda n: "sensor" in n),
        ("sim, then real (fine-tuned, simulation mixed in)", "sim+real",
         lambda n: "real_selfsup_cotrain" in n),
        ("sim, then real (fine-tuned)", "sim+real",
         lambda n: "real_selfsup" in n and not any(k in n for k in ("motion", "cotrain", "bias", "l2x"))),
        ("sim, then real (motion only)", "sim+real", lambda n: "real_selfsup_motion" in n),
        ("sim v1, deployment scenes", "sim", lambda n: "scenes" in n),
        ("sim + real (v4, co-trained)", "sim+real", lambda n: "/v4_s" in n),
        ("sim + real (v4, real weight 2)", "sim+real", lambda n: "/v4_w2" in n),
        ("real only", "real", lambda n: "real_only" in n and "real5" not in n),
        ("real only, 5 takes", "real", lambda n: "real5_only" in n)]


ARMS_BY_NAME = {a: g for a, g, _ in ARMS}


def arm_of(name: str) -> str:
    return next((a for a, _, f in ARMS if f(name)), "other")


def report(rep: dict, md_path: Path, png_path: Path | None) -> None:
    """The table by arm (real test p50 / p90, paired bootstrap against v3 seed 0, out of session,
    both synthetic scores), the rank correlations, and the scatter plots."""
    from .tracklets import paired_bootstrap
    rows = rep["rows"]
    ref = [np.asarray(e) for e in rows["v3/v3_s0"]["real_errors"]]
    extra = next((k for k in next(iter(rows.values())) if k.startswith("extra_")), None)
    L = ["# Synthetic validation against real performance", "",
         "Generated by `python -m lrn.sim2real`. Each model is scored three ways (see the module): the "
         "standard synthetic benchmark (open loop, 60 Hz, truth; 0.5 s forecast p50 on world v1), the "
         "protocol-matched synthetic benchmark (spheres between rails at 30 fps, the real centroid's "
         "noise and drift, loop forecasts scored against observations), and the held-out real test "
         "takes (8 takes, 25 tracks; noise scale tuned on the training takes). The interval is a "
         "paired bootstrap over tracks against v3 seed 0 (negative: better).", "",
         "| model | arm | standard v1 (mm) | matched (mm) | real p50 (mm) | real p90 (mm) | vs v3 s0: p50 "
         "difference (mm) |" + (" out of session p50 (mm) |" if extra else ""),
         "|---|---|---|---|---|---|---|" + ("---|" if extra else "")]
    for n, r in sorted(rows.items(), key=lambda kv: [a for a, _, _ in ARMS].index(arm_of(kv[0]))
                       if arm_of(kv[0]) != "other" else 99):
        ci = paired_bootstrap(ref, [np.asarray(e) for e in r["real_errors"]])["p50_diff_ci_mm"]
        L.append(f"| {n} | {arm_of(n)} | {r['standard_v1_mm']:.1f} | {r['matched_p50_mm']:.1f} | "
                 f"{r['real_p50_mm']:.1f} | {r['real_p90_mm']:.1f} | "
                 + ("-" if n == "v3/v3_s0" else f"[{ci[0]:+.1f}, {ci[1]:+.1f}]") + " |"
                 + (f" {r[extra]['p50_mm']:.1f} |" if extra else ""))
    c = correlations(rows, keep=lambda n, r: no_real(n))
    for title, cc in (("models not trained on real data", c), ("all models", correlations(rows))):
        L += ["", f"**Rank correlation with the real test p50, {title}** (Spearman, 95 % bootstrap over "
              "models):", ""]
        for k, lab in (("standard_v1_mm", "standard synthetic, world v1"),
                       ("standard_v0_mm", "standard synthetic, world v0"),
                       ("matched_p50_mm", "protocol-matched synthetic")):
            L.append(f"- {lab}: rho {cc[k]['rho']:+.2f} [{cc[k]['ci'][0]:+.2f}, {cc[k]['ci'][1]:+.2f}] "
                     f"({cc[k]['models']} models)")
    if rep.get("ablation"):
        abl = rep["ablation"]
        ns = [n for n in abl if n in rows and n in c["_names"]]
        real = np.array([rows[n]["real_p50_mm"] for n in ns])
        std = np.array([rows[n]["standard_v1_mm"] for n in ns])
        rng = np.random.default_rng(0)
        idx = [rng.choice(len(ns), len(ns)) for _ in range(2000)]
        L += ["", f"**Which part of the matched protocol matters** ({len(ns)} models not trained on real "
              "data; each variant's "
              "noise scale tuned on its own simulated set; interval: 95 % bootstrap over models; the "
              "last column: the variant's rho minus the standard benchmark's, same resamples):", "",
              "| synthetic benchmark | rho | 95 % interval | gain over standard |", "|---|---|---|---|"]
        rs = [spearman(std[i], real[i]) for i in idx]
        L.append(f"| standard (all world v1 scenes, open loop, 60 Hz, truth) | {spearman(std, real):+.2f} | "
                 f"[{np.quantile(rs, 0.025):+.2f}, {np.quantile(rs, 0.975):+.2f}] | - |")
        for v in [c for c in STANDARD_CUTS if all(c in abl[n] for n in ns)] + list(VARIANTS):
            x = np.array([abl[n][v] for n in ns])
            rv = [spearman(x[i], real[i]) for i in idx]
            d = np.array(rv) - np.array(rs)
            L.append(f"| {v} | {spearman(x, real):+.2f} | [{np.quantile(rv, 0.025):+.2f}, "
                     f"{np.quantile(rv, 0.975):+.2f}] | [{np.quantile(d, 0.025):+.2f}, "
                     f"{np.quantile(d, 0.975):+.2f}] |")
    L += ["", "**Robustness**, models not trained on real data (rho for standard v1 / matched):", ""]
    for lab, keep in SUBSETS.items():
        cs = correlations(rows, keep=keep)
        L.append(f"- {lab} ({cs['matched_p50_mm']['models']} models): standard v1 "
                 f"{cs['standard_v1_mm']['rho']:+.2f} [{cs['standard_v1_mm']['ci'][0]:+.2f}, "
                 f"{cs['standard_v1_mm']['ci'][1]:+.2f}], matched {cs['matched_p50_mm']['rho']:+.2f} "
                 f"[{cs['matched_p50_mm']['ci'][0]:+.2f}, {cs['matched_p50_mm']['ci'][1]:+.2f}]")
    fams = sorted({family(n) for n in rows if n != "constant velocity" and no_real(n)})
    lo = {k: [] for k in ("standard_v1_mm", "matched_p50_mm")}
    for f in fams:
        cs = correlations(rows, keep=lambda n, r, f=f: no_real(n) and family(n) != f)
        for k in lo:
            lo[k].append(cs[k]["rho"])
    L.append(f"- leave one family out ({len(fams)} families): standard v1 rho "
             f"{min(lo['standard_v1_mm']):+.2f} to {max(lo['standard_v1_mm']):+.2f}, matched "
             f"{min(lo['matched_p50_mm']):+.2f} to {max(lo['matched_p50_mm']):+.2f}")
    md_path.write_text("\n".join(L) + "\n")
    if png_path is None:      # the table only: the figure needs the optional "plots" extra
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fam = {"baseline": ("0.45", "s"), "sim": ("#2a78d6", "o"), "sim+real": ("#8a4fbf", "D"),
           "real": ("#d6602a", "^")}
    for ax, k, lab in ((axes[0], "standard_v1_mm", "standard synthetic benchmark (mm)"),
                       (axes[1], "matched_p50_mm", "protocol-matched synthetic benchmark (mm)")):
        for n, r in rows.items():
            f = next((g for a, g, _ in ARMS if a == arm_of(n)), "sim")
            col, mk = fam[f]
            ax.scatter(r[k], r["real_p50_mm"], color=col, marker=mk, s=34, edgecolor="white", linewidth=0.8)
        ax.set_xlabel(lab)
        ax.set_title(f"Spearman rho {c[k]['rho']:+.2f} (models not trained on real data)", fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].set_xscale("log")
    axes[0].set_ylabel("real test, 0.5 s forecast p50 (mm)")
    for f, (col, mk) in fam.items():
        axes[1].scatter([], [], color=col, marker=mk, label=f)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=110)


def arms_figure(rows: dict, png_path: Path) -> None:
    """Per training arm, each model's real test p50 (same session) and out-of-session p50: the
    session prior against transfer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    extra = next((k for k in next(iter(rows.values())) if k.startswith("extra_")), None)
    show = [a for a, _, _ in ARMS if any(arm_of(n) == a for n in rows)]
    fam = {"baseline": "0.45", "sim": "#2a78d6", "sim+real": "#8a4fbf", "real": "#d6602a"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(show) + 1.2), sharey=True)
    for ax, key, title in ((axes[0], "real_p50_mm", "real test, same session: 0.5 s p50 (mm)"),
                           (axes[1], extra, "another session (1 track): 0.5 s p50 (mm)")):
        for y, a in enumerate(show):
            vals = [(r[key]["p50_mm"] if isinstance(r[key], dict) else r[key]) for n, r in rows.items()
                    if arm_of(n) == a and key in r]
            ax.scatter(vals, [y] * len(vals), color=fam[ARMS_BY_NAME[a]], s=30, edgecolor="white", zorder=3)
        v3 = [r[key]["p50_mm"] if isinstance(r[key], dict) else r[key] for n, r in rows.items()
              if arm_of(n) == "sim v1 (v3)"]
        ax.axvspan(min(v3), max(v3), color="#2a78d6", alpha=0.10, zorder=1)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(show)))
    axes[0].set_yticklabels(show, fontsize=9)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("takes")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default=str(OUT / "results" / "sim2real.json"))
    ap.add_argument("--windows", type=int, default=20000)
    ap.add_argument("--report", action="store_true", help="only write the table and figure from --out")
    ap.add_argument("--ablation", action="store_true", help="RQ2: which part of the matched protocol matters")
    ap.add_argument("--publish", action="store_true", help="the table in docs/, the figure in docs/img/")
    a = ap.parse_args()
    if a.ablation:
        torch.set_grad_enabled(False)
        ablation(json.loads(Path(a.out).read_text()), Path(a.out))
        return
    if a.report:
        rep = json.loads(Path(a.out).read_text())
        rep["correlations"] = correlations(rep["rows"])
        root = Path(__file__).resolve().parent.parent
        md = root / "docs" / "results_sim2real.md" if a.publish else OUT / "results" / "results_sim2real.md"
        png = root / "docs" / "img" / "sim2real.png" if a.publish else OUT / "results" / "sim2real.png"
        report(rep, md, png)
        arms_figure(rep["rows"], png.with_name("sim2real_arms.png"))
        print(f"-> {md}, {png}, {png.with_name('sim2real_arms.png')}")
        return
    torch.set_grad_enabled(False)
    out = Path(a.out)
    rep = json.loads(out.read_text()) if out.exists() else {"rows": {}}
    rows = rep["rows"]
    rd = real_data(a.takes, a.extra)
    tune_set, test_set = matched_set(3000, seed=7), matched_set(6000, seed=8)
    print(f"matched sets: {len(tune_set['obs'])} tuning, {len(test_set['obs'])} test tracks", flush=True)
    std = {}
    for w in ("v1", "v0"):
        es = EpisodeSet(sim.simulate(2000, seed=2, world=w), torch.device("cpu"), noise_seed=202)
        std[w] = (es, *es.sample_index(a.windows, torch.Generator().manual_seed(2024)))
    models = {"constant velocity": ConstantVelocity()}
    for p in a.models:
        models[f"{Path(p).parent.name}/{Path(p).stem}"] = p
    for name, m in models.items():
        if name in rows and "real_p50_mm" in rows[name]:
            continue
        pred = load(m, torch.device("cpu")) if isinstance(m, str) else m
        row = {"standard_v1_mm": standard_score(pred, *std["v1"]),
               "standard_v0_mm": standard_score(pred, *std["v0"])}
        ms = matched_score(pred, tune_set, test_set)
        row.update({"matched_p50_mm": ms["p50_mm"], "matched_p90_mm": ms["p90_mm"],
                    "matched_tuned": ms["tuned"]})
        rs = real_score(pred, rd)
        row.update({"real_p50_mm": rs["p50_mm"], "real_p90_mm": rs["p90_mm"], "real_tuned": rs["tuned"],
                    "real_track_median_mm": rs["track_median_p50_mm"], "real_errors": rs["errors"],
                    **{f"extra_{k}": v for k, v in rs.items() if k in rd["extra"]}})
        rows[name] = row
        print(f"{name:>40s}: standard v1 {row['standard_v1_mm']:6.1f} v0 {row['standard_v0_mm']:6.1f} | "
              f"matched {row['matched_p50_mm']:6.1f} | real {row['real_p50_mm']:6.1f} mm", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep))
    rep["correlations"] = correlations(rows)
    out.write_text(json.dumps(rep))
    print(json.dumps(rep["correlations"], indent=1))


if __name__ == "__main__":
    main()
