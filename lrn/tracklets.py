"""Per-object tracks from recorded takes with several objects, and the real-data test set.

    python -m lrn.tracklets PATH/TO/TAKES              # extract, split, score the baselines
    python -m lrn.tracklets PATH/TO/TAKES --finetune   # also fine-tune v3 on the training tracks
    python -m lrn.tracklets PATH/TO/TAKE --save out/run.rrd   # one take in Rerun: v3 on every track

A take's labelled object points are clustered per frame (lrn.cloud.cluster, 2 cm). A cluster that
reaches more than MAX_TOP above the belt (a hand pushing the objects is labelled "object" too) or is
wider than MAX_WIDTH (two objects merged) is not a single object and is left out. Clusters are
linked over time: each live track predicts its next position at constant velocity, clusters are
taken greedily by distance inside a gate, an unclaimed cluster starts a track, and a track ends
after MAX_MISS frames without one. A track is kept if it is seen for MIN_FRAMES frames and moves
MIN_TRAVEL. Its observations are the clusters' centroids in the model's frame (Take.to_model),
turned so that the track moves toward +x (the simulator's belt direction) if it moved toward -x.

The split is fixed before any training: takes sorted by name, every third one is the test set.
Scoring is lrn.take's: from every settled frame of a test track, the loop forecasts 0.5 s ahead and
is compared with the observation that then arrives (no ground truth on real data).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cloud import cluster
from .take import CENTROID_SIGMA, OBJECT_LABELS, Take, scene_vector

GATE = 0.08            # m, plus the track's speed times the frames since it was last seen
MAX_MISS = 6           # frames
MIN_FRAMES = 45        # 1.5 s at 30 fps
MIN_TRAVEL = 0.15      # m
MIN_POINTS = 60
MAX_TOP = 0.10         # m above the belt: a cluster reaching higher is a hand or an arm, not an object
MAX_WIDTH = 0.10       # m, largest horizontal extent: wider is two objects merged (one is 5-8 cm)
Q_SCALE_GRID = (0.5, 1, 2, 4, 8, 16, 32)       # the model's own sigma, scaled
SIGMA_A_GRID = (1, 3, 10, 30, 100)             # m/s^2, a fixed process noise
FIXED = ", fixed noise"
SIGMA_OBS_GRID = (0.0025, 0.005, 0.01, 0.02, 0.04)   # m, the centroid's assumed measurement std
R_TUNED = ", R tuned"


@dataclass(frozen=True)
class Linking:
    """How clusters become tracks. BENCHMARK (the test set) is strict: a track ends after a short
    miss and must travel far from where it started, so hands and merged pairs rarely get scored.
    VIEW keeps an object tracked through the frames where it is not a clean single cluster (merged,
    occluded): the track coasts unobserved, its gate stops growing at gate_max, and it ends only when
    it has been missing for max_miss frames or its prediction leaves the take's box."""
    max_miss: int = MAX_MISS
    gate_max: float = float("inf")    # m, cap on the gate that grows while the track is missing
    min_frames: int = MIN_FRAMES
    min_travel: float = MIN_TRAVEL    # m
    path_travel: bool = False         # travel along the path (True) or start to end (False)
    max_top: float = MAX_TOP
    leave_box: bool = False           # end a track whose prediction leaves the take's box


BENCHMARK = Linking()
VIEW = Linking(max_miss=45, gate_max=0.15, min_frames=15, path_travel=True, max_top=0.30, leave_box=True)
TRAIN = Linking(max_miss=45, gate_max=0.15, min_frames=15, path_travel=True, leave_box=True)  # VIEW, no hands


@dataclass
class Track:
    take: str
    frames: np.ndarray          # (n,) take frame indices where the object was observed
    z: np.ndarray               # (n, 3) centroids, model frame, turned to move toward +x
    extent: np.ndarray          # (3,) median half-extent (m)
    flipped: bool               # turned 180 degrees about z (it moved toward -x)
    n_points: np.ndarray        # (n,)

    @property
    def travel(self) -> float:
        return float(np.linalg.norm(self.z[-1, :2] - self.z[0, :2]))

    @property
    def path_length(self) -> float:
        return float(np.linalg.norm(np.diff(self.z[:, :2], axis=0), axis=1).sum())

    def world(self, take: Take) -> np.ndarray:
        """The observations in the take's own frame (undoing the turn toward +x)."""
        return take.from_model(self.z * np.array([-1, -1, 1], np.float32) if self.flipped else self.z)


def learned_centres(obs_net, clusters: list, cams, rng, samples: int = 8) -> list[np.ndarray]:
    """A measurement model's centre for each cluster (points, cameras), averaged over point subsets."""
    from .pointenc import object_features
    feats, cents = [], []
    for P, C in clusters:
        fs = [object_features(P, C, cams, rng) for _ in range(samples)]
        feats.append(np.stack([f[0] for f in fs]))
        cents.append(fs[0][2])
    x = torch.from_numpy(np.concatenate(feats))
    with torch.no_grad():
        o = obs_net(x, torch.ones(x.shape[:2], dtype=torch.bool))
    dp = (o["dp"] if isinstance(o, dict) else o[0]).numpy().reshape(len(clusters), samples, 3).mean(1)
    return [c + d for c, d in zip(cents, dp, strict=True)]


def single_object(p: np.ndarray, max_top: float = MAX_TOP) -> bool:
    """The labelled points of one rolling object, not a hand (too high) or two merged (too wide)."""
    top = np.percentile(p[:, 2], 98)
    width = (np.percentile(p[:, :2], 98, 0) - np.percentile(p[:, :2], 2, 0)).max()
    return bool(top <= max_top and width <= MAX_WIDTH)


def extract(take: Take, name: str, obs_net=None, link: Linking = BENCHMARK) -> list[Track]:
    """obs_net: a measurement model (ObjectNet or PointObsNet) for the clusters' centres; default:
    the raw centroid. link: BENCHMARK (the test set) or VIEW (keep objects tracked, for display)."""
    live: list[dict] = []
    done: list[dict] = []
    cams = [type("Cam", (), {"position": tuple(p)}) for p in take.to_model(take.cam_pos)]
    rng = np.random.default_rng(0)
    for i in range(len(take)):
        fr = take.frame(i)
        m = np.isin(fr.label, OBJECT_LABELS)
        dets = []
        if m.sum() >= MIN_POINTS:
            P = take.to_model(fr.xyz[m])
            C = fr.cam[m]
            groups = [g for g in cluster(P, radius=0.02, min_points=MIN_POINTS)
                      if single_object(P[g], link.max_top)]
            centres = (learned_centres(obs_net, [(P[g], C[g]) for g in groups], cams, rng)
                       if obs_net is not None and groups else [P[g].mean(0) for g in groups])
            for g, c in zip(groups, centres, strict=True):
                p = P[g]
                dets.append((c.astype(np.float32), (np.percentile(p, 98, 0) - np.percentile(p, 2, 0)) / 2,
                             len(g)))
        # predict every live track, then greedy nearest matching inside the gate
        pairs = []
        for ti, tr in enumerate(live):
            dt = i - tr["f"][-1]
            pred = tr["z"][-1] + tr["v"] * dt
            gate = min(GATE + np.linalg.norm(tr["v"]) * dt, link.gate_max)
            for di, (c, _, _) in enumerate(dets):
                d = float(np.linalg.norm(c - pred))
                if d < gate:
                    pairs.append((d, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, (c, e, n) = live[ti], dets[di]
            dt = i - tr["f"][-1]
            v_new = (c - tr["z"][-1]) / dt
            tr["v"] = v_new if len(tr["f"]) < 3 else 0.7 * tr["v"] + 0.3 * v_new
            tr["f"].append(i)
            tr["z"].append(c)
            tr["e"].append(e)
            tr["n"].append(n)
        for di, (c, e, n) in enumerate(dets):
            if di not in used_d:
                live.append({"f": [i], "z": [c], "e": [e], "n": [n], "v": np.zeros(3)})
        still = []
        for tr in live:
            gone = i - tr["f"][-1] > link.max_miss
            if link.leave_box and not gone:                    # its prediction has left the box
                pred = tr["z"][-1] + tr["v"] * (i - tr["f"][-1])
                gone = not take.in_box(take.from_model(pred[None]))[0]
            (done if gone else still).append(tr)
        live = still
    done += live
    out = []
    for tr in done:
        z = np.array(tr["z"], np.float32)
        travel = (np.linalg.norm(np.diff(z[:, :2], axis=0), axis=1).sum() if link.path_travel
                  else np.linalg.norm(z[-1, :2] - z[0, :2]))
        if len(tr["f"]) < link.min_frames or travel < link.min_travel:
            continue
        flipped = bool(z[-1, 0] < z[0, 0])
        if flipped:
            z = z * np.array([-1, -1, 1], np.float32)
        out.append(Track(name, np.array(tr["f"]), z, np.median(np.array(tr["e"]), 0), flipped,
                         np.array(tr["n"])))
    return out


def split(names: list[str]) -> tuple[list[str], list[str]]:
    """Fixed before any training: sorted by name, every third take is the test set."""
    names = sorted(names)
    test = names[2::3]
    return [n for n in names if n not in test], test


def as_measurement(tr: Track, n_frames: int) -> dict:
    """A track as lrn.take.measure's output (per take frame), for lrn.take.track."""
    seen = np.zeros(n_frames, bool)
    cen = np.zeros((n_frames, 3), np.float32)
    seen[tr.frames] = True
    cen[tr.frames] = tr.z
    return {"seen": seen, "centroid": cen}


def track_errors(tracks: list[Track], take_frames: dict, pred, kw: dict, shape: float, rail_w: float,
                 rail_h: float, fps: float, sigma_obs: float = CENTROID_SIGMA) -> list[np.ndarray]:
    """Per track: the 0.5 s forecast errors (m) from each of its settled frames; sigma_obs: the
    measurement std the filter assumes."""
    from .take import track as run_loop
    sub = max(1, round(60 / fps))
    out = []
    for tr in tracks:
        meas = as_measurement(tr, take_frames[tr.take])
        z = meas["centroid"]
        scene = scene_vector(tr.extent, 1.5, shape=shape, rail_w=rail_w, rail_h=rail_h)
        r = run_loop(z, np.full_like(z, sigma_obs ** 2), meas["seen"], pred, kw, scene, sub,
                     horizons=(0.5,))
        out.append(np.asarray(r.get("forecast_errors_0.5", [])))
    return out


def summary(errs: list[np.ndarray]) -> dict:
    e = np.concatenate([x for x in errs if len(x)]) * 1e3
    med = [np.median(x) * 1e3 for x in errs if len(x)]
    return {"forecasts": int(len(e)), "p50_mm": float(np.median(e)), "p90_mm": float(np.quantile(e, 0.9)),
            "track_median_p50_mm": float(np.median(med))}


def _pooled(errs: list[np.ndarray], keep: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The kept tracks' errors pooled and sorted, and the position in keep of each value's track."""
    vals = np.concatenate([errs[k] for k in keep])
    owner = np.concatenate([np.full(len(errs[k]), i) for i, k in enumerate(keep)])
    o = np.argsort(vals, kind="stable")
    return vals[o], owner[o]


def _median_p90(vals: np.ndarray, owner: np.ndarray, counts: np.ndarray) -> tuple[float, float]:
    """np.median and np.quantile(., 0.9) of a resample's pooled errors (kept track i repeated counts[i]
    times), from the sorted pool with NumPy's own formulas (linear method), so the results are
    bit-identical to concatenating the resample."""
    cw = np.cumsum(counts[owner])
    n = int(cw[-1])
    at = lambda k: vals[np.searchsorted(cw, k, side="right")]                       # noqa: E731
    med = at(n // 2) if n % 2 else (at(n // 2 - 1) + at(n // 2)) / 2
    v = (n - 1) * 0.9
    lo = int(np.floor(v))
    a, b = at(lo), at(min(lo + 1, n - 1))
    g, d = v - lo, b - a
    return med, (b - d * (1 - g) if g >= 0.5 else a + d * g)


def paired_bootstrap(a: list[np.ndarray], b: list[np.ndarray], n: int = 2000, seed: int = 0) -> dict:
    """Tracks resampled with replacement: the 95 % interval of the pooled p50 and p90 differences
    (b - a, mm); negative means b is better. Each resample's statistics are computed from the sorted
    pools and the tracks' repeat counts, not by concatenating the resample (same numbers, faster)."""
    rng = np.random.default_rng(seed)
    keep = [k for k in range(len(a)) if len(a[k]) and len(b[k])]
    draws = rng.choice(np.arange(len(keep)), (n, len(keep)))     # the same draws as n calls of size len(keep)
    pa, pb = _pooled(a, keep), _pooled(b, keep)
    d50, d90 = [], []
    for row in draws:
        c = np.bincount(row, minlength=len(keep))
        (ma, qa), (mb, qb) = _median_p90(*pa, c), _median_p90(*pb, c)
        d50.append((mb - ma) * 1e3)
        d90.append((qb - qa) * 1e3)
    q = lambda d: [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]      # noqa: E731
    return {"p50_diff_ci_mm": q(d50), "p90_diff_ci_mm": q(d90)}


def noise_kw(key: str, value: float) -> dict:
    """The filter settings for one noise parameter: q_scale scales the model's own sigma; sigma_a is a
    fixed process noise (the model, if any, gives only the mean)."""
    if key == "q_scale":
        return {"q_scale": value, "sigma_a": 1.0}
    return {"q_scale": 1.0, "sigma_a": value, "model_noise": False}


def tune(tracks, take_frames, pred, key: str, grid, shape, rail_w, rail_h, fps,
         sigma_obs: float = CENTROID_SIGMA) -> tuple[float, dict]:
    """The model's one noise parameter, chosen on training tracks by the pooled 0.5 s median error."""
    scores = {}
    for g in grid:
        kw = noise_kw(key, g)
        scores[g] = summary(track_errors(tracks, take_frames, pred, kw, shape, rail_w, rail_h, fps,
                                         sigma_obs))["p50_mm"]
    best = min(scores, key=scores.get)
    return best, scores


def tune_joint(tracks, take_frames, pred, key: str, grid, shape, rail_w, rail_h, fps) -> tuple[tuple, dict]:
    """The process noise and the measurement std together (SIGMA_OBS_GRID x grid), on training tracks."""
    scores = {}
    for so in SIGMA_OBS_GRID:
        _, sc = tune(tracks, take_frames, pred, key, grid, shape, rail_w, rail_h, fps, so)
        scores.update({(so, g): v for g, v in sc.items()})
    return min(scores, key=scores.get), scores


def centroid_noise(tracks: list[Track]) -> float:
    """The centroid's measurement std, estimated from the tracks themselves: for white noise of std s
    the second difference over consecutive frames has std sqrt(6) s (the motion's share, a dt^2, is
    about 1 mm at 30 fps); a robust (MAD) estimate, per axis, then averaged."""
    d2 = []
    for t in tracks:
        ok = np.flatnonzero((np.diff(t.frames[:-1]) == 1) & (np.diff(t.frames[1:]) == 1))
        d2.append(t.z[ok + 2] - 2 * t.z[ok + 1] + t.z[ok])
    d = np.concatenate(d2)
    mad = np.median(np.abs(d - np.median(d, 0)), 0) * 1.4826
    return float(np.mean(mad) / np.sqrt(6))


def results_md(rep: dict) -> str:
    cotrain = ", fine-tuning co-trained with simulation" if rep.get("cotrain") else ""
    L = ["# Real takes: held-out test set" + cotrain, "",
         f"Generated by `python -m lrn.tracklets` ({len(rep['takes'])} takes of 25 Sep 2026, not in the "
         "repo). "
         f"Test: every third take by name ({len(rep['test'])} takes, {rep['tracks_test']} tracks, "
         f"{rep['observations_test']} observations), fixed before any training; training: the other takes "
         f"({rep['tracks_train']} tracks). Each model's noise scale is tuned on the training tracks. The "
         "0.5 s forecast from every settled frame of a test track is compared with the observation that "
         f"then arrives (the object's {rep.get('measurement', 'centroid')} centre; no ground truth). "
         "The intervals are paired bootstrap 95 % "
         "intervals over tracks (negative: better than the reference).", "",
         "| model | tuned | p50 (mm) | p90 (mm) | median over tracks (mm) | vs constant velocity: p50 / p90 "
         "difference (mm) | vs v3: p50 / p90 difference (mm) |", "|---|---|---|---|---|---|---|"]
    ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"                                  # noqa: E731
    for n, r in rep["result"].items():
        t = rep.get("tuned", {}).get(n)
        vs_cv = r.get("vs_constant_velocity")
        vs_v3 = r.get("vs_v3")
        L.append(f"| {n} | {t['key'] + ' ' + str(t['value']) if t else '-'} | {r['p50_mm']:.1f} | "
                 f"{r['p90_mm']:.1f} | {r['track_median_p50_mm']:.1f} | "
                 f"{ci(vs_cv['p50_diff_ci_mm']) + ' / ' + ci(vs_cv['p90_diff_ci_mm']) if vs_cv else '-'} | "
                 f"{ci(vs_v3['p50_diff_ci_mm']) + ' / ' + ci(vs_v3['p90_diff_ci_mm']) if vs_v3 else '-'} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("takes", help="a directory of takes (with --save: one take)")
    ap.add_argument("--save", help="write a Rerun recording of one take (VIEW linking, v3 on every track)")
    ap.add_argument("--finetune", action="store_true", help="fine-tune v3 on the training tracks (no labels)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=1, help="fine-tuning seeds")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--extra", nargs="*", help="out-of-session takes, scored with the same settings")
    ap.add_argument("--motion-only", action="store_true",
                    help="fine-tune only the acceleration output (sigma and memory frozen)")
    ap.add_argument("--mode", choices=("all", "motion", "bias"), default="all",
                    help="which weights fine-tuning may change (E2): all, the acceleration rows, "
                         "the output biases")
    ap.add_argument("--anchor-l2", type=float, default=0.0, help="L2 anchor to v3's weights (E2)")
    ap.add_argument("--select-tuned", action="store_true",
                    help="early stopping scores each candidate at its best noise scale (the E2 rerun)")
    ap.add_argument("--results-name", default=None, help="write out/results/<name>.json instead")
    ap.add_argument("--load", nargs="*", help="already fine-tuned checkpoints to score (no training)")
    ap.add_argument("--cotrain", type=float, default=0.0,
                    help="also train on simulated world-v1 sequences, with this weight (0: real only)")
    ap.add_argument("--tune", action="store_true", help="tune each model's noise scale on training tracks")
    ap.add_argument("--filter-noise", choices=("model", "fixed", "both"), default="model",
                    help="the filter's process noise: the model's sigma scaled (q_scale), a fixed sigma_a "
                         "(the model gives only the mean), or both as separate rows")
    ap.add_argument("--tune-obs", action="store_true",
                    help="also tune the measurement std jointly with the process noise (extra rows)")
    ap.add_argument("--shape", choices=("box", "sphere"), default="sphere")
    ap.add_argument("--object-net", help="an ObjectNet checkpoint: measure the clusters' centres with it")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.save:
        save_rerun(a.takes, a.save)
        return
    from .model import CHECKPOINTS, OUT, V21, load, output_paths
    obs_net = None
    if a.object_net:
        from .objects import ObjectNet
        obs_net = ObjectNet()
        obs_net.load_state_dict(torch.load(a.object_net, map_location="cpu", weights_only=True)["state"])
        obs_net.eval()
    from .predict import ConstantVelocity
    root = Path(a.takes)
    names = sorted(d.name for d in root.iterdir() if (d / "index.json").exists())
    train, test = split(names)
    tracks, frames_of, geom = {}, {}, {}
    for n in names:
        tk = Take(root / n)
        frames_of[n] = len(tk)
        geom[n] = (tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
        tracks[n] = extract(tk, n, obs_net)
        tr = tracks[n]
        print(f"{n} {'TEST ' if n in test else 'train'} {len(tk)} frames: {len(tr)} tracks, "
              f"{sum(len(t.frames) for t in tr)} observations, flipped {sum(t.flipped for t in tr)}",
              flush=True)
    rail_w, rail_h, fps = geom[names[0]]
    shape = 1.0 if a.shape == "sphere" else 0.0
    models = {"constant velocity": ConstantVelocity(),
              "v2.1": load(V21, torch.device("cpu")),
              "v3": load(CHECKPOINTS / "v3_s0.pt", torch.device("cpu"))}
    test_tracks = [t for n in test for t in tracks[n]]
    train_tracks = [t for n in train for t in tracks[n]]
    if a.finetune:
        from .selfsup import fine_tune
        fit_takes, val_takes = split(train)                   # validation: every third training take
        fit_tracks = [t for n in fit_takes for t in tracks[n]]
        val_tracks = [t for n in val_takes for t in tracks[n]]
        seqs = sequences(fit_tracks, shape, rail_w, rail_h, fps)
        print(f"fine-tuning v3 on {len(seqs)} tracks ({int(seqs.seen.sum())} observations), early stopping "
              f"on {len(val_tracks)} validation tracks from {len(val_takes)} training takes", flush=True)

        def validate(net):                             # --select-tuned: each candidate at its best scale
            qs = Q_SCALE_GRID if a.select_tuned else (4.0,)
            return min(summary(track_errors(val_tracks, frames_of, net, {"q_scale": q, "sigma_a": 1.0},
                                            shape, rail_w, rail_h, fps))["p50_mm"] for q in qs)
        mix = None
        if a.cotrain:                                          # simulated world-v1 sequences alongside
            from . import sim
            from .selfsup import from_sim
            mix = from_sim(sim.simulate(2000, seed=0, world="v1"), noise=0.003, every=round(60 / fps))
            print(f"co-training with {len(mix)} simulated world-v1 trajectories (weight {a.cotrain})",
                  flush=True)
        suffix = ("_motion" if a.motion_only else "") + ("" if a.mode == "all" else f"_{a.mode}") + \
            (f"_l2x{a.anchor_l2:g}" if a.anchor_l2 else "") + ("_sel" if a.select_tuned else "")
        for seed in range(a.seeds):
            torch.set_grad_enabled(True)
            _, path = fine_tune(str(CHECKPOINTS / "v3_s0.pt"), seqs, steps=a.steps, batch=64, lr=a.lr,
                                seed=seed, tag=f"v3_real_selfsup{suffix}_s{seed}",
                                validate=validate, mix=mix, mix_weight=a.cotrain or 1.0,
                                motion_only=a.motion_only, mode=a.mode, anchor_l2=a.anchor_l2)
            models[f"v3 self-sup s{seed}"] = load(path, torch.device("cpu"))
    for path in a.load or []:                                  # fine-tuned earlier: score only
        models[Path(path).stem] = load(path, torch.device("cpu"))
    torch.set_grad_enabled(False)
    args = (shape, rail_w, rail_h, fps)
    kws, tuned = {}, {}
    fixed = a.filter_noise == "fixed" or a.filter_noise == "both"
    for name, pred in list(models.items()):
        cv = isinstance(pred, ConstantVelocity)
        variants = [("sigma_a", name)] if cv else []
        if not cv and a.filter_noise in ("model", "both"):
            variants.append(("q_scale", name))
        if not cv and fixed:
            variants.append(("sigma_a", name + FIXED))
            models[name + FIXED] = pred
            if a.filter_noise == "fixed":
                del models[name]
        for key, row in variants:
            if a.tune:
                grid = SIGMA_A_GRID if key == "sigma_a" else Q_SCALE_GRID
                best, scores = tune(train_tracks, frames_of, pred, key, grid, *args)
                tuned[row] = {"key": key, "value": best, "train_p50_mm": scores}
                print(f"{row}: {key} tuned on the training tracks -> {best} ({scores})", flush=True)
            else:
                best = 10.0 if key == "sigma_a" else 2.0
            kws[row] = noise_kw(key, best)
    obs = {n: CENTROID_SIGMA for n in models}
    est = centroid_noise(train_tracks)
    print(f"centroid noise estimated on the training tracks: {est * 1e3:.1f} mm (assumed "
          f"{CENTROID_SIGMA * 1e3:.0f} mm)", flush=True)
    if a.tune_obs:
        for name, pred in [(n, p) for n, p in models.items() if FIXED not in n]:
            key = "sigma_a" if isinstance(pred, ConstantVelocity) else "q_scale"
            (so, best), scores = tune_joint(train_tracks, frames_of, pred, key,
                                            SIGMA_A_GRID if key == "sigma_a" else Q_SCALE_GRID, *args)
            row = name + R_TUNED
            models[row], kws[row], obs[row] = pred, noise_kw(key, best), so
            tuned[row] = {"key": f"sigma_obs {so * 1e3:g} mm, {key}", "value": best,
                          "train_p50_mm": {f"{k[0]}|{k[1]}": v for k, v in scores.items()}}
            print(f"{row}: sigma_obs {so}, {key} {best} ({scores[(so, best)]:.1f} mm on training)",
                  flush=True)
    errs = {n: track_errors(test_tracks, frames_of, p, kws[n], *args, obs[n]) for n, p in models.items()}
    res = {n: summary(e) for n, e in errs.items()}
    for n in models:
        if n != "constant velocity":
            res[n]["vs_constant_velocity"] = paired_bootstrap(errs["constant velocity"], errs[n])
        ref = "v3" if "v3" in errs else "v3" + FIXED
        if n != ref and ("self-sup" in n or "selfsup" in n or n.startswith("v3")):
            res[n]["vs_v3"] = paired_bootstrap(errs[ref], errs[n])
    for k, v in res.items():
        print(f"{k:>24s}: {v}", flush=True)
    extra = {}
    for path in a.extra or []:                                 # out-of-session takes: never trained on
        tk = Take(path)
        name = Path(path).name
        frames_of[name] = len(tk)
        ex_tracks = extract(tk, name, obs_net)
        ex_args = (shape, tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
        extra[name] = {"tracks": len(ex_tracks),
                       "models": {n: summary(track_errors(ex_tracks, frames_of, p, kws[n], *ex_args, obs[n]))
                                  for n, p in models.items()} if ex_tracks else {}}
        for n, r in extra[name]["models"].items():
            print(f"{name} {n:>24s}: {r}", flush=True)
    rep = {"harness": "lrn.tracklets", "takes": names, "test": test, "shape": a.shape,
           "measurement": "ObjectNet" if obs_net is not None else "centroid",
           "tracks_train": len(train_tracks), "tracks_test": len(test_tracks),
           "observations_test": int(sum(len(t.frames) for t in test_tracks)), "tuned": tuned,
           "steps": a.steps, "seeds": a.seeds, "lr": a.lr, "cotrain": a.cotrain,
           "motion_only": a.motion_only, "mode": a.mode, "anchor_l2": a.anchor_l2,
           "select_tuned": a.select_tuned,
           "filter_noise": a.filter_noise,
           "centroid_noise_estimate_mm": est * 1e3, "result": res,
           "extra": extra}
    js, md = output_paths(a.publish, a.results_name or
                          "real_takes" + ("_objectnet" if obs_net is not None else ""))
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(OUT.parent)}")


class RealData:
    """Real training data for a process model, from the training takes only (the test takes and any
    out-of-session take are never read): the fit takes' tracks as self-supervised sequences, and a
    validation score on the other training takes (every third, as in the fine-tuning runs)."""

    def __init__(self, takes: str | Path, shape: str = "sphere", q_scale: float = 8.0,
                 n_fit: int | None = None):
        root = Path(takes)
        names = sorted(d.name for d in root.iterdir() if (d / "index.json").exists())
        train, _ = split(names)
        fit, val = split(train)
        if n_fit is not None:                  # fewer real takes (a learning curve); validation unchanged
            fit = fit[:n_fit]
            train = fit + val
        self.frames_of, tracks = {}, {}
        for n in train:
            tk = Take(root / n)
            self.frames_of[n] = len(tk)
            tracks[n] = extract(tk, n, link=TRAIN)
            if n == names[0] or not hasattr(self, "geom"):
                self.geom = (tk.belt_half if tk.rails else 0.0, tk.rail_h, tk.fps)
        self.shape = 1.0 if shape == "sphere" else 0.0
        self.fit_tracks = [t for n in fit for t in tracks[n]]
        self.val_tracks = [t for n in val for t in tracks[n]]
        self.seqs = sequences(self.fit_tracks, self.shape, *self.geom)
        self.q_scale = q_scale
        self.fit, self.val = fit, val

    def __repr__(self) -> str:
        return (f"real data: {len(self.fit_tracks)} fit tracks ({int(self.seqs.seen.sum())} observations, "
                f"{len(self.fit)} takes), {len(self.val_tracks)} validation tracks ({len(self.val)} takes)")

    def validate(self, net) -> float:
        """The 0.5 s forecast p50 (mm) on the validation tracks, at a fixed noise scale."""
        e = track_errors(self.val_tracks, self.frames_of, net, noise_kw("q_scale", self.q_scale),
                         self.shape, *self.geom)
        return summary(e)["p50_mm"]


COLOURS = [(42, 120, 214), (230, 110, 40), (40, 170, 90), (200, 60, 160), (150, 110, 40), (90, 90, 220)]


def follow(tr: Track, take: Take, net, q_scale: float = 8.0, coast: int = VIEW.max_miss) -> dict:
    """The loop over one track, predicting every frame: observed frames are corrected, the frames in
    between (merged, occluded, missed) and up to `coast` frames after the last observation are
    predicted only, until the belief leaves the take's box. -> per frame (take frame index): the
    belief, the 0.5 s forecast (both in the take's frame), whether it was observed, the forecast
    error (mm) when the observation 0.5 s later exists."""
    from .loop import Tracker
    from .predict import T
    from .take import _clone
    sub = max(1, round(60 / take.fps))
    h = round(0.5 * take.fps)
    turn = np.array([-1, -1, 1], np.float32) if tr.flipped else np.ones(3, np.float32)
    back = lambda p: take.from_model(p * turn)                                     # noqa: E731
    scene = scene_vector(tr.extent, 1.5, shape=1.0, rail_w=take.belt_half if take.rails else 0.0,
                         rail_h=take.rail_h)
    R = torch.full((1, 3), CENTROID_SIGMA ** 2)
    obs = {int(f): torch.from_numpy(z) for f, z in zip(tr.frames, tr.z, strict=True)}
    f0, f1 = int(tr.frames[0]), int(tr.frames[-1])
    trk = Tracker(net, obs[f0][None, None].expand(1, T, 3).clone(), scene, q_scale=q_scale)
    trk.reset(torch.tensor([0]), obs[f0][None], R)
    out = {"belief": {}, "forecast": {}, "observed": {}, "error_mm": {}}
    with torch.no_grad():
        for f in range(f0 + 1, min(f1 + coast, len(take) - 1) + 1):
            for k in range(sub):
                trk.predict()
                if k < sub - 1:
                    trk.correct(trk.p, torch.tensor([False]))
            seen = f in obs
            trk.correct(obs.get(f, trk.p[0])[None], torch.tensor([seen]), R)
            b = back(trk.p[0].numpy()[None])[0]
            if f > f1 and not take.in_box(b[None])[0]:
                break
            c = _clone(trk)
            path = [c.p[0].numpy().copy()]
            for _ in range(h * sub):
                c.predict()
                c.correct(c.p, torch.tensor([False]))
                path.append(c.p[0].numpy().copy())
            out["belief"][f], out["forecast"][f], out["observed"][f] = b, back(np.array(path)), seen
            if f - f0 >= 10 and (f + h) in obs:
                out["error_mm"][f] = float(np.linalg.norm(path[-1] - obs[f + h].numpy())) * 1e3
    return out


def save_rerun(path: str | Path, out: str | Path, q_scale: float = 8.0) -> None:
    """One take in Rerun: the points, and for every track (VIEW linking) v3's belief (a sphere 75 %
    transparent when observed, so the object shows through it, and 90 % when only predicted), its
    0.5 s forecast, the measured trail and the forecast error."""
    import rerun as rr

    from .model import CHECKPOINTS, load
    take = Take(path)
    name = Path(path).name
    net = load(CHECKPOINTS / "v3_s0.pt", torch.device("cpu"))
    tracks = extract(take, name, link=VIEW)
    runs = [follow(t, take, net, q_scale) for t in tracks]
    worlds = [t.world(take) for t in tracks]
    spans = [(int(t.frames[0]), max(r["belief"])) for t, r in zip(tracks, runs, strict=True)]
    print(f"{name}: {len(tracks)} tracks, predicted over frames {spans}")
    rr.init(f"lerealitynet_{name}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rr.save(str(out))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for i in range(len(take)):
        rr.set_time("frame", sequence=i)
        fr = take.frame(i)
        obj = np.isin(fr.label, OBJECT_LABELS)
        keep = obj | (take.in_box(fr.xyz) & (np.arange(len(fr.xyz)) % 3 == 0))
        rr.log("world/points", rr.Points3D(fr.xyz[keep], colors=fr.rgb[keep], radii=0.0013))
        for k, (tr, run, zw) in enumerate(zip(tracks, runs, worlds, strict=True)):
            col, base = COLOURS[k % len(COLOURS)], f"world/track_{k}"
            if i not in run["belief"]:
                if i == max(run["belief"]) + 1:
                    rr.log(base, rr.Clear(recursive=True))
                continue
            past = zw[(tr.frames <= i) & (tr.frames > i - 30)]
            if len(past) > 1:
                rr.log(f"{base}/measured", rr.LineStrips3D([past], colors=[(250, 250, 250)], radii=0.003))
            r = float(np.mean(tr.extent))
            alpha = 64 if run["observed"][i] else 25       # 75 % transparent if observed, 90 % if predicted
            rr.log(f"{base}/belief", rr.Ellipsoids3D(centers=[run["belief"][i]], half_sizes=[(r, r, r)],
                                                     colors=[col + (alpha,)], fill_mode="solid"))
            rr.log(f"{base}/forecast", rr.LineStrips3D([run["forecast"][i]], colors=[col], radii=0.006))
            rr.log(f"{base}/forecast_end", rr.Points3D([run["forecast"][i][-1]], colors=[col], radii=0.014))
            if i in run["error_mm"]:
                rr.log(f"forecast_error_mm/track_{k}", rr.Scalars(run["error_mm"][i]))
    rr.disconnect()
    print(f"-> {out}  (open with: rerun {out})")


def sequences(tracks: list[Track], shape: float, rail_w: float, rail_h: float, fps: float):
    """Tracks as self-supervised observation sequences on the model's 60 Hz grid (padded, unseen
    after their end)."""
    from .selfsup import Sequences, _fill
    sub = max(1, round(60 / fps))
    lens = [(t.frames[-1] - t.frames[0]) * sub + 1 for t in tracks]
    F = max(lens)
    Z = np.zeros((len(tracks), F, 3), np.float32)
    seen = np.zeros((len(tracks), F), bool)
    scenes = []
    for k, t in enumerate(tracks):
        idx = (t.frames - t.frames[0]) * sub
        Z[k, idx], seen[k, idx] = t.z, True
        Z[k] = _fill(Z[k], seen[k])
        scenes.append(scene_vector(t.extent, 1.5, shape=shape, rail_w=rail_w, rail_h=rail_h)[0])
    return Sequences(torch.from_numpy(Z), torch.full(Z.shape, CENTROID_SIGMA ** 2), torch.from_numpy(seen),
                     torch.stack(scenes), sub)


if __name__ == "__main__":
    main()
