"""The conveyor benchmark: forecasts to 3 s on real ball and egg takes, scored like the team's.

    python -m lrn.conveyor cache TAKES_DIR            # -> out/conveyor/tracks.pkl (once, ~12 min)
    python -m lrn.conveyor bench --split val          # -> out/results/conveyor_val.json

Data: the clean single-object takes of 16, 17, 22 and 23 Sep 2026 (the survey's ball and egg lists,
lrn.e4), the same recording days as the team's conveyor release, which is not reachable from here.
Tracks are lrn.tracklets' benchmark tracks (raw centroids, 30 fps, hands and merged pairs left out),
kept in the model frame WITHOUT the turn toward +x, so the belt keeps one direction per take.

The rig (lrn.conveyor rig): the belt state of each take is the conveyor motor's run bit, from the
team's recording registry (demo_benchmark, registry/registry.csv; takes whose belt changed state are
left out), and so is the object; the channel between the rails is the day's median of the takes'
detected channels (a take's own detection fails on about one in eight), and every take is re-centred
on it. A running belt moves toward +x in the model frame; its speed is measured on the training
day's running takes.

The split is E4's, fixed in September before any of this: balls train on 22 Sep, validate on 16 Sep,
test on 23 Sep; eggs train on 16 Sep, validate on 17 Sep, test on 23 Sep.

Protocol (the team's NEXUS benchmark, as its README defines it): an anchor at every second
observation of a track with at least 0.3 s of track before it and 1 s after it. From the anchor the
predictor forecasts 3 s. ADE@H is the mean 3-D error over the observations within H of the anchor;
FDE@H the error at the last of them; a horizon is scored only if the window has an observation in
[0.8 H, H]. H = 0.5, 1, 2, 3 s. The headline is the mean over windows (the team's); the median is
also reported. Unlike the team's release, there is no ground truth: the target is the observed
centroid.
"""
from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import OUT

DAYS = ("20260916", "20260917", "20260922", "20260923")
SPLITS = {"balls": {"train": "20260922", "val": "20260916", "test": "20260923"},
          "eggs": {"train": "20260916", "val": "20260917", "test": "20260923"}}
LISTS = {"balls": "ball_takes.txt", "eggs": "egg_takes.txt"}
CACHE = OUT / "conveyor" / "tracks.pkl"
RIG = OUT / "conveyor" / "rig.json"
HORIZONS = (0.5, 1.0, 2.0, 3.0)
PAST, FUTURE = 0.3, 1.0          # s of track needed before and after an anchor


@dataclass
class RigTake:
    """One take's tracks and the rig as the take shows it (model frame)."""
    name: str
    obj: str                     # balls | eggs
    day: str
    fps: float
    n_frames: int
    rails: bool
    rail_w: float                # half-width of the channel between the rails' inner faces (m)
    rail_h: float
    tracks: list = field(default_factory=list)    # (frames (n,), z (n, 3), extent (3,))
    moving: bool = False         # the belt (the motor's run bit, set by apply_rig)
    obj_code: int = 1            # the team's object code: 0 red ball, 1 yellow ball, 2 egg


def cache(root: Path) -> list[RigTake]:
    from .take import Take
    from .tracklets import extract
    out = []
    for obj, lst in LISTS.items():
        allowed = set((root / "logs" / lst).read_text().split())
        for n in sorted(allowed):
            if not (root / n / ".done").exists() or n[4:12] not in DAYS:
                continue
            tk = Take(root / n)
            rt = RigTake(n, obj, n[4:12], tk.fps, len(tk), tk.rails, tk.belt_half, tk.rail_h)
            for tr in extract(tk, n):
                z = tr.z * np.array([-1, -1, 1], np.float32) if tr.flipped else tr.z
                rt.tracks.append((tr.frames, z.astype(np.float32), tr.extent.astype(np.float32)))
            out.append(rt)
            print(f"{n} {obj}: {len(rt.tracks)} tracks", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


RELEASE_NPZ = Path.home() / "dev" / "Movendi" / "datasets" / "team" / "sept2-release" / "data_withomega.npz"
RELEASE_RAILS = (-0.138, 0.140)    # m: the rail planes of the Sept 2 rig (v6's, as iMODE's benchmark uses)
RELEASE_SPLIT = {"train": "train", "val": "validation", "test": "test"}
# m: each object's fitted radius (v6's ball_params; the eggs' mean semi-axis), as the team converts
# with; the team's benchmark uses a per-clip sphere fit from annotations this copy does not hold
RELEASE_RADIUS = {0: 0.0352, 1: 0.0352, 2: 0.0354}


def load_release(obj: str | None = None, split: str | None = None, path: Path = RELEASE_NPZ) -> list[RigTake]:
    """The team's Sept 2 causal release (sphere-fit centres, ~30 Hz, the release's own split), one
    RigTake per segment, in our rig frame: y re-centred between the rail planes, z = 0 on the belt.
    The radius is the object's fitted one (RELEASE_RADIUS). The belt state is the
    release's code."""
    z = np.load(path)
    lo, hi = RELEASE_RAILS
    y0 = (lo + hi) / 2
    out = []
    for i, (s, n) in enumerate(zip(z["segment_start"], z["segment_count"], strict=True)):
        code = int(z["object_type_code"][i])
        o = "eggs" if code == 2 else "balls"
        if (obj and o != obj) or (split and z["split_label"][i] != RELEASE_SPLIT[split]):
            continue
        sl = slice(int(s), int(s + n))
        t = z["time_s"][sl].astype(np.float64)
        fps = 1.0 / float(np.median(np.diff(t)))
        fr = np.round((t - t[0]) * fps).astype(int)
        keep = np.concatenate([[True], np.diff(fr) > 0])                 # one observation per frame
        c = z["centers"][sl].astype(np.float32) - np.array([0.0, y0, 0.0], np.float32)
        r = RELEASE_RADIUS[code]
        tk = RigTake(f"seg{i:03d}", o, "20260902", fps, int(fr[-1]) + 1, True, (hi - lo) / 2, 0.03,
                     [(fr[keep], c[keep], np.full(3, r, np.float32), (t - t[0])[keep],
                       z["quality"][sl].astype(np.float64)[keep])])
        tk.moving, tk.obj_code = bool(z["belt_state_code"][i]), code
        out.append(tk)
    return out


def load(obj: str | None = None, split: str | None = None) -> list[RigTake]:
    takes = apply_rig(pickle_takes())
    if obj:
        takes = [t for t in takes if t.obj == obj]
        if split:
            takes = [t for t in takes if t.day == SPLITS[obj][split]]
    return takes


# ---------------------------------------------------------------------------------------------------
# The rig as each take shows it
# ---------------------------------------------------------------------------------------------------
REST_SPEED = 0.03        # m/s: below this a ball is at rest (the team's threshold)
PLAUSIBLE_HALF = (0.08, 0.16)      # m: a detected channel half-width outside this is a failed detection


def rig(root: Path, registry: Path) -> dict:
    """-> out/conveyor/rig.json: per take, the motor's belt state and the object (registry), the take's
    own channel detection (lrn.take.Take); per day, the median plausible channel."""
    import csv
    import json

    from .take import Take
    reg = {r["recording_id"]: r for r in csv.DictReader(registry.open())}
    takes, days = {}, {}
    for tk in pickle_takes():
        t = Take(root / tk.name)
        r = reg.get(tk.name, {})
        takes[tk.name] = {"belt": r.get("belt_state", ""), "objects": r.get("objects", ""),
                          "y0": t.belt_y0, "half": t.belt_half, "rail_h": t.rail_h}
    for d in DAYS:
        v = np.array([(x["y0"], x["half"], x["rail_h"]) for k, x in takes.items() if k[4:12] == d
                      and PLAUSIBLE_HALF[0] < x["half"] < PLAUSIBLE_HALF[1]])
        days[d] = {"y0": float(np.median(v[:, 0])), "half": float(np.median(v[:, 1])),
                   "rail_h": float(np.median(v[:, 2])), "takes": len(v)}
    out = {"takes": takes, "days": days, "registry": str(registry)}
    RIG.write_text(json.dumps(out, indent=1))
    return out


def apply_rig(takes: list[RigTake]) -> list[RigTake]:
    """The motor's belt state and the registry's object on each take, the day's channel, the take
    re-centred on it. Takes whose belt changed state (or is unknown) are dropped."""
    import json
    if not RIG.exists():
        return takes
    rg = json.loads(RIG.read_text())
    out = []
    for tk in takes:
        r = rg["takes"].get(tk.name)
        if r is None or r["belt"] not in ("moving", "stopped"):
            continue
        d = rg["days"][tk.day]
        tk.moving = r["belt"] == "moving"
        tk.obj = "eggs" if "egg" in r["objects"] else "balls" if "pickleball" in r["objects"] else tk.obj
        shift = np.array([0.0, r["y0"] - d["y0"], 0.0], np.float32)       # to_model subtracted the take's y0
        tk.tracks = [(fr, z + shift, ext, *x) for fr, z, ext, *x in tk.tracks]
        tk.rails, tk.rail_w, tk.rail_h = True, d["half"], d["rail_h"]
        out.append(tk)
    return out


def pickle_takes() -> list[RigTake]:
    class _Here(pickle.Unpickler):                 # our own cache, written by cache() above; run as
        def find_class(self, module, name):        # `python -m lrn.conveyor`, its class says __main__
            return RigTake if name == "RigTake" else super().find_class(module, name)
    with CACHE.open("rb") as f:
        return _Here(f).load()


def _speeds(fr: np.ndarray, z: np.ndarray, fps: float, gap: int = 5) -> np.ndarray:
    """Horizontal velocity over `gap` frames, where the track has both ends (n, 2); NaN elsewhere."""
    v = np.full((len(fr), 2), np.nan)
    j = np.searchsorted(fr, fr + gap)
    ok = (j < len(fr))
    ok[ok] &= fr[j[ok]] == fr[ok] + gap
    v[ok] = (z[j[ok], :2] - z[ok, :2]) / (gap / fps)
    return v


def rest_height(takes: list[RigTake]) -> float:
    """The raw centroid's height above the belt for a ball at rest (it sees the top of the ball), minus
    the ball's radius: the centroid-to-centre offset. From the given (training) takes only."""
    dz = []
    for tk in takes:
        for fr, z, ext, *_ in tk.tracks:
            v = _speeds(fr, z, tk.fps)
            s = np.linalg.norm(v, axis=1)
            low = s < REST_SPEED
            if low.sum() >= 5:
                dz.append(np.median(z[low, 2]) - float(np.mean(ext)))
    return float(np.median(dz)) if dz else 0.0


def belt_speed(takes: list[RigTake]) -> float:
    """The running belt's speed (m/s, toward +x) from the given (training) takes: the median x-velocity
    of the running takes' frames that move steadily along the belt (a ball carried by it)."""
    vx = []
    for tk in takes:
        if not tk.moving:
            continue
        for fr, z, *_ in tk.tracks:
            v = _speeds(fr, z, tk.fps, gap=10)
            ok = ~np.isnan(v[:, 0]) & (np.abs(v[:, 1]) < 0.03) & (v[:, 0] > 0.1) & (v[:, 0] < 0.3)
            vx.append(v[ok, 0])
    return float(np.median(np.concatenate(vx)))


# ---------------------------------------------------------------------------------------------------
# Windows and scoring
# ---------------------------------------------------------------------------------------------------
STEPS = 180                      # forecasts on the model's 60 Hz grid, 3 s
T_PRED = np.arange(1, STEPS + 1) / 60.0


@dataclass
class Track:
    """One track in the rig frame (the model frame, re-centred on the day's channel): the belt runs
    toward +x, z = 0 on the belt, observations shifted down by the centroid-to-centre offset (so a
    resting ball's centre sits at its radius)."""
    take: RigTake
    t: np.ndarray                # (n,) s from the track's first observation
    p: np.ndarray                # (n, 3)
    radius: float
    extent: np.ndarray           # (3,)
    moving: bool                 # the belt
    belt_vx: float               # m/s along +x (0 when stopped)
    anchors: np.ndarray          # observation indices
    quality: np.ndarray | None = None   # the release's per-observation quality (the team's model reads it)


def tracks(takes: list[RigTake], dz: float, vb: float, stride: int = 2) -> list[Track]:
    """Every track with at least one anchor; dz the centroid-to-centre offset and vb the running belt's
    speed, both measured on the training day. Anchors: every second valid observation; on the team's
    release (day 20260902) the team's own rule, the even observations that are valid."""
    out = []
    for tk in takes:
        for fr, z, ext, *extra in tk.tracks:           # extra (the release): exact times, quality
            t = extra[0] if extra else (fr - fr[0]) / tk.fps
            q = z.astype(np.float64) - np.array([0.0, 0.0, dz])
            i = np.arange(len(t))
            ok = (t >= PAST) & (t[-1] - t >= FUTURE)
            anchors = i[ok & (i % stride == 0)] if tk.day == "20260902" else i[ok][::stride]
            if len(anchors):
                out.append(Track(tk, t, q, float(np.mean(ext)), ext, tk.moving, vb if tk.moving else 0.0,
                                 anchors, extra[1] if extra else None))
    return out


def interp_path(p0: np.ndarray, p: np.ndarray, tq: np.ndarray) -> np.ndarray:
    """A forecast (STEPS, 3) on T_PRED, with p0 at t = 0, at the times tq (linear)."""
    tt = np.concatenate([[0.0], T_PRED])
    pp = np.concatenate([p0[None], p])
    return np.stack([np.interp(tq, tt, pp[:, k]) for k in range(3)], -1)


def score_track(tr: Track, fc: np.ndarray) -> list[dict]:
    """fc (n_anchor, STEPS, 3): per window, ADE and FDE (m) at each horizon it reaches."""
    rows = []
    for a, f in zip(tr.anchors, fc, strict=True):
        dt = tr.t - tr.t[a]
        sel = (dt > 1e-9) & (dt <= HORIZONS[-1] + 1e-9)
        tq, y = dt[sel], tr.p[sel]
        e = np.linalg.norm(interp_path(tr.p[a], f, tq) - y, axis=1)
        r = {"take": tr.take.name, "moving": tr.moving}
        for h in HORIZONS:
            m = tq <= h + 1e-9
            if m.any() and tq[m][-1] >= 0.8 * h:
                r[f"ade{h:g}"], r[f"fde{h:g}"] = float(e[m].mean()), float(e[m][-1])
        rows.append(r)
    return rows


def summarise(rows: list[dict]) -> dict:
    """Mean over windows (the team's headline) and median, in cm, per horizon; also by belt state."""
    out = {}
    for name, keep in (("all", lambda r: True), ("stopped", lambda r: not r["moving"]),
                       ("moving", lambda r: r["moving"])):
        sub = [r for r in rows if keep(r)]
        d = {"windows": len(sub)}
        for h in HORIZONS:
            a = np.array([r[f"ade{h:g}"] for r in sub if f"ade{h:g}" in r]) * 100
            f = np.array([r[f"fde{h:g}"] for r in sub if f"fde{h:g}" in r]) * 100
            if len(a):
                d[f"{h:g}s"] = {"n": len(a), "ade_mean": float(a.mean()), "ade_p50": float(np.median(a)),
                                "fde_mean": float(f.mean())}
        out[name] = d
    return out


def clip_bootstrap(rows_a: list[dict], rows_b: list[dict], key: str, n: int = 2000, seed: int = 0) -> list:
    """95 % interval of mean(b) - mean(a) (cm) for one metric, takes resampled with replacement (the
    team resamples clips; a take is our clip). Both lists hold the same windows in the same order."""
    takes = sorted({r["take"] for r in rows_a})
    idx = {k: [i for i, r in enumerate(rows_a) if r["take"] == k and key in r] for k in takes}
    a = np.array([r.get(key, np.nan) for r in rows_a]) * 100
    b = np.array([r.get(key, np.nan) for r in rows_b]) * 100
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        pick = np.concatenate([idx[takes[j]] for j in rng.integers(0, len(takes), len(takes))]).astype(int)
        if len(pick):
            d.append(np.nanmean(b[pick] - a[pick]))
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


# ---------------------------------------------------------------------------------------------------
# Predictors: forecast(track) -> (n_anchor, STEPS, 3), causal (only observations up to the anchor)
# ---------------------------------------------------------------------------------------------------
def ls_slope(t: np.ndarray, p: np.ndarray, i: int, n: int = 4) -> np.ndarray:
    """The team's v0: least-squares slope over the last n observations up to i."""
    lo = max(0, i - n + 1)
    if i - lo < 1:
        return np.zeros(3)
    tt, pp = t[lo:i + 1] - t[i], p[lo:i + 1]
    tc = tt - tt.mean()
    return (tc[:, None] * (pp - pp.mean(0))).sum(0) / max((tc * tc).sum(), 1e-9)


class Hold:
    name = "hold"

    def forecast(self, tr: Track) -> np.ndarray:
        return np.repeat(tr.p[tr.anchors][:, None], STEPS, 1)


class ConstVel:
    name = "const_vel"

    def forecast(self, tr: Track) -> np.ndarray:
        v = np.stack([ls_slope(tr.t, tr.p, i) for i in tr.anchors])
        return tr.p[tr.anchors][:, None] + v[:, None] * T_PRED[None, :, None]


class Loop:
    """The reality-model loop (lrn.loop.Tracker) run over the track at 60 Hz from its first
    observation, every observation corrected in; from each anchor, a copy of the loop's state is
    rolled 3 s ahead with no observations (all anchors of a track in one batch)."""

    STATE = ("p", "v", "P00", "P01", "P11", "hist", "h", "last_action")

    def __init__(self, pred, kw: dict, name: str, shape: float = 1.0, phys: dict | None = None):
        """phys: for a model that reads the physics (v4): the rig's fitted mu, e and crr; g is 9.81 and
        the belt speed the measured one (0 on a stopped belt)."""
        self.pred, self.kw, self.name, self.shape, self.phys = pred, kw, name, shape, phys

    def scene(self, tr: Track):
        from .sim import S
        from .take import scene_vector
        tk = tr.take
        sc = scene_vector(tr.extent, TWIN_X_END if self.phys else 1.5, shape=self.shape,
                          rail_w=tk.rail_w if tk.rails else 0.0, rail_h=tk.rail_h)
        if self.phys:
            sc[0, S["g"]], sc[0, S["vb"]] = 9.81, tr.belt_vx
            for k in ("mu", "e", "crr"):
                sc[0, S[k]] = self.phys[k]
        return sc

    def anchor_states(self, tr: Track):
        """The loop run over the whole track; -> a Tracker holding, as one batch, its state at every
        anchor (after that anchor's observation is corrected in)."""
        import torch

        from .loop import Tracker
        from .predict import T
        from .take import CENTROID_SIGMA
        fps = tr.take.fps
        frames = np.round(tr.t * fps).astype(int)
        z = torch.from_numpy(tr.p.astype(np.float32))
        R = torch.full((1, 3), CENTROID_SIGMA ** 2)
        sub = max(1, round(60 / fps))
        no = torch.tensor([False])
        with torch.no_grad():
            trk = Tracker(self.pred, z[0][None, None].expand(1, T, 3).clone(), self.scene(tr), **self.kw)
            trk.reset(torch.tensor([0]), z[0][None], R)
            snaps, k_obs, want = [], 1, set(tr.anchors.tolist())
            if 0 in want:
                snaps.append({k: getattr(trk, k).clone() for k in self.STATE if hasattr(trk, k)})
            for f in range(frames[0] + 1, frames[-1] + 1):
                for s in range(sub):
                    trk.predict()
                    if s < sub - 1:
                        trk.correct(trk.p, no)
                seen = k_obs < len(frames) and frames[k_obs] == f
                trk.correct(z[k_obs][None] if seen else trk.p, torch.tensor([seen]), R)
                if seen:
                    if k_obs in want:
                        snaps.append({k: getattr(trk, k).clone() for k in self.STATE if hasattr(trk, k)})
                    k_obs += 1
        c = Tracker.__new__(Tracker)
        c.__dict__.update(trk.__dict__)
        for k in snaps[0]:
            setattr(c, k, torch.cat([s[k] for s in snaps]))
        c.scene = trk.scene.expand(len(snaps), -1)
        if getattr(c, "r_support", None) is not None:
            c.r_support = c.r_support.expand(len(snaps))
        return c

    @staticmethod
    def rollout(c):
        """The loop rolled STEPS frames ahead with no observations -> (B, STEPS, 3) positions (a
        tensor; differentiable when run with gradients)."""
        import torch
        unseen = torch.zeros(len(c.p), dtype=torch.bool)
        out = []
        for _ in range(STEPS):
            c.predict()
            c.correct(c.p, unseen)
            out.append(c.p)
        return torch.stack(out, 1)

    def forecast(self, tr: Track) -> np.ndarray:
        import torch
        c = self.anchor_states(tr)
        with torch.no_grad():
            return self.rollout(c).double().numpy()


class TeamModel:
    """The team's ContactSwitchReal, as its benchmark runs it (PhI_iMODE, branch anamika,
    nexus_benchmark/bench/baselines.py): three seeds averaged, its own belt speed (0.2 m/s x the belt
    flag), the residual faded after 1 s, history resampled to 60 Hz from past observations with the
    team's 4-observation velocities, quality 1, eggs given as the yellow ball (out of its schema)."""

    def __init__(self, root: Path, ckpts=("real_B_damping_s0.pt", "real_B_damping_s1.pt",
                                          "real_B_damping_s2.pt"), name: str = "team_real_B_damping_x3"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("team_model", root / "model.py")
        km = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(km)                                 # the team's own file, unchanged
        self.models = [km.load_checkpoint(str(root / "results" / c), str(root / "hybrid_B.pt"))
                       for c in ckpts]
        self.name = name

    def forecast(self, tr: Track) -> np.ndarray:
        import torch
        grid = np.arange(-15, 1) / 60.0
        vs = np.stack([ls_slope(tr.t, tr.p, i) for i in range(len(tr.t))])
        H = []
        for a in tr.anchors:
            th = tr.t[:a + 1] - tr.t[a]
            h = np.zeros((16, 7), np.float32)
            for k in range(3):
                h[:, k] = np.interp(grid, th, tr.p[:a + 1, k])
                h[:, 3 + k] = np.interp(grid, th, vs[:a + 1, k])
            h[:, 6] = 1.0 if tr.quality is None else np.interp(grid, th, tr.quality[:a + 1])
            h[-1, :3], h[-1, 3:6] = tr.p[a], vs[a]
            H.append(h)
        hist = torch.from_numpy(np.stack(H))
        n = len(H)
        obj = torch.zeros(n, 2)
        obj[:, min(tr.take.obj_code, 1)] = 1.0          # the team's rule: eggs given as the yellow ball
        belt = torch.full((n,), float(tr.moving))
        r = torch.full((n,), tr.radius, dtype=torch.float32)
        v0 = hist[:, -1, 3:6].clone()
        preds = []
        with torch.no_grad():
            for m, ck in self.models:
                o = m(hist, obj, belt, r, v0, steps=STEPS, residual_horizon=1.0,
                      spin_init=ck.get("spin_init", "zero"))
                preds.append(o[:, :, :3].numpy())
        return np.mean(preds, 0)


SUPPORTED = 0.012       # m: a ball whose centre is less than this above its resting height is on the belt


class RigPhysics:
    """The simulator (lrn.sim, world v1's sphere: Coulomb friction toward the belt, rolling resistance,
    restitution on the belt and the rails) rolled 3 s from the anchor's state, with the rig's
    parameters. State: the anchor's observation and the team's 4-observation velocity; a ball on the
    belt starts on it (height = radius, no vertical speed) rolling without slip relative to the belt.
    params: mu, crr, e (belt and rails), rail (m added to the day's channel half-width), vb (m/s, None:
    the measured belt speed). observed_start: the path is shifted by the snap (observed anchor minus
    the simulator's start), so it starts at the observation (rig_physics_obs)."""

    def __init__(self, params: dict, name: str = "rig_physics", observed_start: bool = False):
        self.params, self.name, self.observed_start = params, name, observed_start

    def forecast(self, tr: Track) -> np.ndarray:
        from . import sim
        S = sim.S
        n = len(tr.anchors)
        pr = self.params
        sc = np.zeros((n, len(sim.SCENE_COLS)))
        sc[:, S["x_end"]], sc[:, S["z_floor"]] = 100.0, -1.0
        sc[:, [S["hx"], S["hy"], S["hz"]]] = tr.radius
        sc[:, S["g"]] = 9.81
        sc[:, S["vb"]] = tr.belt_vx if pr.get("vb") is None or not tr.moving else pr["vb"]
        sc[:, S["e"]], sc[:, S["mu"]], sc[:, S["crr"]] = pr["e"], pr["mu"], pr["crr"]
        sc[:, S["shape"]] = 1.0
        sc[:, S["rail_w"]] = tr.take.rail_w + pr.get("rail", 0.0)
        sc[:, S["rail_h"]] = max(tr.take.rail_h, 0.03)
        p = tr.p[tr.anchors].copy()
        v = np.stack([ls_slope(tr.t, tr.p, i) for i in tr.anchors])
        on = p[:, 2] - tr.radius < SUPPORTED
        p[on, 2], v[on, 2] = tr.radius, 0.0
        lim = sc[:, S["rail_w"]] - tr.radius
        p[:, 1] = np.clip(p[:, 1], -lim, lim)
        snap = tr.p[tr.anchors] - p if self.observed_start else np.zeros_like(p)
        w = np.zeros((n, 3))
        u = sc[:, S["vb"]]
        w[on, 0], w[on, 1] = -v[on, 1] / tr.radius, (v[on, 0] - u[on]) / tr.radius
        yaw = np.zeros(n)
        out = np.zeros((n, STEPS, 3))
        dts = sim.DT / sim.SUBSTEPS
        for k in range(STEPS):
            for _ in range(sim.SUBSTEPS):
                sim.step(p, v, sc, dts, w, yaw)
            out[:, k] = p
        return out + snap[:, None]


def fit_rig(train: list[Track], n: int = 64, seed: int = 0,
            observed_start: bool = False) -> tuple[dict, dict]:
    """The rig's physical parameters by random search on the training day (log-uniform where the
    range spans decades), scored by the mean of ADE at 1 s and 3 s; then a local refinement around
    the best. -> (best params, {"score_cm": ..., "tried": n})."""
    rng = np.random.default_rng(seed)

    def draw(c=None, s=1.0):
        if c is None:
            return {"mu": float(np.exp(rng.uniform(np.log(0.05), np.log(1.0)))),
                    "crr": float(np.exp(rng.uniform(np.log(1e-3), np.log(0.05)))),
                    "e": float(rng.uniform(0.05, 0.8)), "rail": float(rng.uniform(-0.02, 0.03))}
        return {"mu": float(np.clip(c["mu"] * np.exp(rng.normal(0, 0.3 * s)), 0.02, 2.0)),
                "crr": float(np.clip(c["crr"] * np.exp(rng.normal(0, 0.3 * s)), 2e-4, 0.1)),
                "e": float(np.clip(c["e"] + rng.normal(0, 0.08 * s), 0.0, 0.95)),
                "rail": float(c["rail"] + rng.normal(0, 0.005 * s))}

    def score(pr):
        rows = run(RigPhysics(pr, observed_start=observed_start), train)
        return 0.5 * (mean_ade(rows, 1.0) + mean_ade(rows, 3.0)) * 100

    best, best_s = None, np.inf
    for k in range(n):
        pr = draw() if k < n // 2 or best is None else draw(best, 1.0 if k < 3 * n // 4 else 0.4)
        s = score(pr)
        if s < best_s:
            best, best_s = pr, s
    return best, {"score_cm": best_s, "tried": n}


# ---------------------------------------------------------------------------------------------------
# The twin: the simulator's world drawn around the rig (v4)
# ---------------------------------------------------------------------------------------------------
TWIN_X_END = 3.0         # m: the belt's end, beyond the cameras' view as on the rig
TWIN = {"r": (0.030, 0.040), "vb": (0.16, 0.23), "stopped": 0.5, "mu": (0.1, 0.8), "crr": (0.004, 0.04),
        "e": (0.3, 0.9), "rail_w": (0.085, 0.11), "rail_h": (0.03, 0.06)}


def simulate_twin(n: int, seed: int, frames: int = 180, kick_frac: float = 0.0, ranges: dict | None = None):
    """A ball on the conveyor between its rails, the world v1 physics, every scene drawn around the rig
    (TWIN: ranges that hold the training day's fit with room on each side; mu and crr log-uniform).
    Launches: rolled along the belt by hand (50 %: on the belt, 0-0.8 m/s in a direction within 45
    degrees of the belt's axis, rolling or sliding), dropped (25 %: 1-15 cm above the belt) and placed
    (25 %: carried by the belt)."""
    from . import sim
    S = sim.S
    TW = {**TWIN, **(ranges or {})}
    rng = np.random.default_rng(seed)
    sc = np.zeros((n, len(sim.SCENE_COLS)))
    r = rng.uniform(*TW["r"], n)
    sc[:, S["x_end"]], sc[:, S["z_floor"]] = TWIN_X_END, -0.5
    for k in ("hx", "hy", "hz"):
        sc[:, S[k]] = r
    sc[:, S["shape"]], sc[:, S["g"]] = 1.0, 9.81
    sc[:, S["vb"]] = np.where(rng.random(n) < TW["stopped"], 0.0, rng.uniform(*TW["vb"], n))
    sc[:, S["mu"]] = np.exp(rng.uniform(*np.log(TW["mu"]), n))
    sc[:, S["crr"]] = np.exp(rng.uniform(*np.log(TW["crr"]), n))
    sc[:, S["e"]] = rng.uniform(*TW["e"], n)
    sc[:, S["rail_w"]] = rng.uniform(*TW["rail_w"], n)
    sc[:, S["rail_h"]] = rng.uniform(*TW["rail_h"], n)
    vb = sc[:, S["vb"]]
    mode = rng.choice(3, n, p=[0.5, 0.25, 0.25])
    p, v, w = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    p[:, 0] = rng.uniform(-0.7, 0.5, n)
    lim = sc[:, S["rail_w"]] - r
    p[:, 1] = rng.uniform(-1, 1, n) * lim
    p[:, 2] = r
    rolled, dropped, placed = mode == 0, mode == 1, mode == 2
    speed = rng.uniform(0.0, 0.8, n)
    ang = rng.uniform(-np.pi / 4, np.pi / 4, n) + np.where(rng.random(n) < 0.5, 0.0, np.pi)
    v[rolled, 0], v[rolled, 1] = (speed * np.cos(ang))[rolled], (speed * np.sin(ang))[rolled]
    rolls = rolled & (rng.random(n) < 0.5)                       # the rest leave the hand sliding
    w[rolls, 0], w[rolls, 1] = (-v[:, 1] / r)[rolls], ((v[:, 0] - vb) / r)[rolls]
    p[dropped, 2] += rng.uniform(0.01, 0.15, dropped.sum())
    v[dropped] = rng.normal(0.0, [0.2, 0.1, 0.3], (dropped.sum(), 3))
    v[placed, 0] = vb[placed]
    yaw = rng.uniform(-np.pi, np.pi, n)
    kick_frame, kick_dv = sim._kicks(n, kick_frac, seed + 1000, (45, frames - 40))
    return sim._integrate(p, v, sc, frames, kick_frame, kick_dv, w, yaw)


WIDE = {"rail_w": (0.085, 0.16)}     # v4wide: a channel range that holds the Sept 2 rig (0.139) too


def train_v4(seed: int, steps: int, horizon: int, tag: str, n_train: int = 16000,
             ranges: dict | None = None, **kw) -> dict:
    """v4: v3-actions' recipe (LatentNet, actions, half the training trajectories pushed once) trained
    in the twin, reading the physics (g, belt speed, mu, e, crr), on the rig's sensor (30 fps, drift).
    ranges: twin ranges replacing TWIN's (v4wide: WIDE)."""
    from .train import train
    return train(seed=seed, steps=steps, horizon=horizon, tag=tag, world="v1", actions=True,
                 train_kicks=0.5, physics_given=True, sensor="matched",
                 train_episodes=simulate_twin(n_train, seed=100 + seed, frames=150 + horizon, kick_frac=0.5,
                                              ranges=ranges),
                 val_episodes=simulate_twin(2000, seed=1, frames=180, ranges=ranges), **kw)


def real_sequences(trs: list[Track], phys: dict):
    """Real tracks as observation sequences on the model's 60 Hz grid (lrn.selfsup.Sequences), each
    with the scene v4 reads on that take (the day's rails, the belt's speed, the fitted physics)."""
    import torch

    from .selfsup import Sequences, _fill
    from .take import CENTROID_SIGMA
    loop = Loop(None, {}, "", 1.0, phys)
    sub = 2
    lens = [int(round(tr.t[-1] * 60)) + 1 for tr in trs]
    F = max(lens)
    Z = np.zeros((len(trs), F, 3), np.float32)
    seen = np.zeros((len(trs), F), bool)
    for k, tr in enumerate(trs):
        idx = np.round(tr.t * 60).astype(int)
        Z[k, idx], seen[k, idx] = tr.p, True
        Z[k] = _fill(Z[k], seen[k])
    scenes = torch.cat([loop.scene(tr) for tr in trs])
    return Sequences(torch.from_numpy(Z), torch.full(Z.shape, CENTROID_SIGMA ** 2), torch.from_numpy(seen),
                     scenes, sub)


def finetune_v4(seed: int, obj: str = "balls", steps: int = 2000, source: str = "ours",
                init: str = "v4_twin", tag: str = "v4_anchored", ranges: dict | None = None) -> Path:
    """v4, anchored (E6's recipe): fine-tuned on the training split's real tracks with the twin's
    simulated observations mixed in at equal weight, early stopping on the validation split's ADE at
    1 s. source "release": the team's Sept 2 release instead of our takes.
    -> the checkpoint (out/models/{tag}_s{seed}.pt)."""
    from .selfsup import fine_tune, from_sim
    from .tracklets import noise_kw
    ld = load_release if source == "release" else load
    train_takes = ld(obj, "train")
    dz = 0.0 if source == "release" else rest_height(train_takes)
    vb = belt_speed(train_takes)
    train, val = tracks(train_takes, dz, vb), tracks(ld(obj, "val"), dz, vb)
    phys = rig_fit(train)
    mix = from_sim(simulate_twin(2000, seed=500 + seed, frames=210, ranges=ranges), noise=0.004, every=2)

    def validate(net):
        return min(mean_ade(run(Loop(net.eval(), noise_kw("q_scale", q), "", 1.0, phys), val))
                   for q in (2, 4, 8, 16)) * 100

    _, path = fine_tune(str(OUT / "models" / f"{init}_s{seed}.pt"), real_sequences(train, phys),
                        steps=steps, batch=64, lr=1e-4, seed=seed, tag=f"{tag}_s{seed}",
                        validate=validate, every=250, mix=mix, mix_weight=1.0)
    return Path(path)


# ---------------------------------------------------------------------------------------------------
# The benchmark
# ---------------------------------------------------------------------------------------------------
# the team model's files (PhI_iMODE), not in git
TEAM_MODEL = Path(__file__).resolve().parents[1] / "out" / "ext" / "team_model"


def run(pred, trs: list[Track]) -> list[dict]:
    rows = []
    for tr in trs:
        rows += score_track(tr, pred.forecast(tr))
    return rows


def mean_ade(rows: list[dict], h: float = 1.0) -> float:
    return float(np.mean([r[f"ade{h:g}"] for r in rows if f"ade{h:g}" in r]))


def tuned_loop(net, name: str, key: str, grid, train: list[Track], shape: float,
               phys: dict | None = None) -> tuple[Loop, dict]:
    """The loop's one noise setting, chosen on the training day by the mean ADE at 1 s."""
    from .tracklets import noise_kw
    scores = {g: mean_ade(run(Loop(net, noise_kw(key, g), name, shape, phys), train)) for g in grid}
    best = min(scores, key=scores.get)
    lp = Loop(net, noise_kw(key, best), name, shape, phys)
    lp.noise = f"{key} {best:g}"
    return lp, scores


_FIT: dict = {}
LAST_RAW: dict = {}


def rig_fit(train: list[Track], observed_start: bool = False) -> dict:
    """The rig's parameters fitted on the training day (once per run and start rule)."""
    key = (id(train), observed_start)
    if key not in _FIT:
        pr, info = fit_rig(train, observed_start=observed_start)
        print(f"rig fit on the training day{' (observed start)' if observed_start else ''}: {pr} "
              f"({info['score_cm']:.2f} cm)", flush=True)
        _FIT[key] = pr
    return _FIT[key]


def predictors(names: list[str], train: list[Track], shape: float) -> list:
    import torch

    from .model import CHECKPOINTS, load
    from .predict import ConstantVelocity
    from .tracklets import Q_SCALE_GRID, SIGMA_A_GRID
    out = []
    for n in names:
        if n == "hold":
            out.append(Hold())
        elif n == "const_vel":
            out.append(ConstVel())
        elif n == "kalman_cv":
            out.append(tuned_loop(ConstantVelocity(), "kalman_cv", "sigma_a", SIGMA_A_GRID, train, shape)[0])
        elif n == "team":
            out.append(TeamModel(TEAM_MODEL))
        elif n == "rig_physics":
            out.append(RigPhysics(rig_fit(train)))
        elif n == "rig_physics_obs":                # the same simulator, its path starting at the observation
            out.append(RigPhysics(rig_fit(train, True), "rig_physics_obs", observed_start=True))
        elif "_e2e_s" in n:                      # v4wide_e2e, v4_e2e (lrn.start): the noise they trained with
            import json

            from .tracklets import noise_kw
            q = json.loads((OUT / "models" / f"{n}.json").read_text())["q_scale"]
            lp = Loop(load(OUT / "models" / f"{n}.pt", torch.device("cpu")), noise_kw("q_scale", q), n, shape,
                      rig_fit(train))
            lp.noise = f"q_scale {q:g}"
            out.append(lp)
        elif n.startswith("v4wide_start"):       # v4wide anchored with a learned start (lrn.start)
            from .start import StartPredictor
            out.append(StartPredictor(OUT / "models" / f"{n}.pt", train))
        elif n.startswith("v4"):                 # v4_twin_s0, v4_anchored_s0: read the fitted rig
            net = load(OUT / "models" / f"{n}.pt", torch.device("cpu"))
            out.append(tuned_loop(net, n, "q_scale", Q_SCALE_GRID, train, shape, rig_fit(train))[0])
        else:                                                   # a checkpoint: v3, v3-actions, a path
            path = Path(n) if n.endswith(".pt") else CHECKPOINTS.parent / n / f"{n.replace('-', '_')}_s0.pt"
            net = load(path, torch.device("cpu"))
            out.append(tuned_loop(net, Path(n).stem, "q_scale", Q_SCALE_GRID, train, shape)[0])
    return out


REFS = ("team", "rig_physics", "const_vel")     # the rows every other row is compared with


def verdicts(rep: dict) -> dict:
    """The pre-registered predictions (docs/design.md, v4), on the rows present."""
    rows = rep["rows"]
    team_row = next((k for k in rows if k.startswith("team")), None)
    out = {}
    if rep.get("source") == "release":                   # predicted for the balls only; eggs reported beside
        return release_verdicts(rep, team_row) if rep.get("object") == "balls" else {}
    v4 = [k for k in rows if k.startswith("v4_twin")]
    if team_row and "rig_physics" in rows:
        ci = rows["rig_physics"]["ci"].get(team_row, {})
        out["1 the fitted simulator beats the team's model at 1 s and 3 s"] = bool(
            ci and ci["ade1"][1] < 0 and ci["ade3"][1] < 0)
    if team_row and v4:
        out["2 v4 beats the team's model at 1 s and 3 s (every seed)"] = all(
            rows[k]["ci"][team_row]["ade1"][1] < 0 and rows[k]["ci"][team_row]["ade3"][1] < 0 for k in v4)
    if v4 and "rig_physics" in rows:
        ref = rows["rig_physics"]["all"]["1s"]["ade_mean"]
        out["3 v4 within 5 % of the fitted simulator at 1 s (every seed)"] = all(
            rows[k]["all"]["1s"]["ade_mean"] <= 1.05 * ref for k in v4)
    pairs = [(k, k.replace("v4_anchored", "v4_twin")) for k in rows if k.startswith("v4_anchored")]
    if pairs and all(b in rows for _, b in pairs):
        out["4 v4 anchored beats v4 at 1 s (every seed)"] = all(
            paired_ci(rep, a, b)[1] < 0 for a, b in pairs)
    return out


def release_verdicts(rep: dict, team_row: str | None) -> dict:
    """The predictions for the team's release (docs/design.md, v4, second addendum)."""
    rows, out = rep["rows"], {}
    wide = [k for k in rows if k.startswith("v4wide_anchored")]
    if team_row and wide:
        out["5 v4wide anchored beats the team's model at 1 s (every seed)"] = all(
            rows[k]["ci"][team_row]["ade1"][1] < 0 for k in wide)
        ref = rows[team_row]["all"]["3s"]["ade_mean"]
        out["6 v4wide anchored within 10 % of the team's model at 3 s or better (every seed)"] = all(
            rows[k]["all"]["3s"]["ade_mean"] <= 1.10 * ref for k in wide)
    if team_row and "rig_physics" in rows:
        ci = rows["rig_physics"]["ci"][team_row]["ade1"]
        out["7 The team's model beats the fitted simulator at 1 s"] = ci[0] > 0
    # predictions 8-15 (v5, v5s) live on the branch experiment/v5-physics-residual
    raw = rep.get("_raw", {})

    def below(x, y, key="ade1"):                        # the interval of x - y below zero
        return clip_bootstrap(raw[y], raw[x], key)[1] < 0

    start = sorted(k for k in raw if k.startswith("v4wide_start_s"))
    if start and all(k.replace("start", "anchored") in raw for k in start):
        out["16 v4wide_start beats v4wide anchored at 1 s (every seed)"] = all(
            below(k, k.replace("start", "anchored")) for k in start)
    if start and team_row:
        out["17 v4wide_start beats the team's model at 1 s (every seed)"] = all(below(k, team_row)
                                                                             for k in start)
        out["18 v4wide_start beats the team's model at 3 s (every seed)"] = all(below(k, team_row, "ade3")
                                                                             for k in start)
    if start:
        out["19 v4wide_start within 5 % of v5s at 1 s or better (every seed, at most 2.36 cm)"] = all(
            rows[k]["all"]["1s"]["ade_mean"] <= 2.36 for k in start)
    e2e = sorted(k for k in raw if k.startswith("v4wide_e2e_s"))
    if e2e and all(k.replace("e2e", "anchored") in raw for k in e2e):
        out["20 v4wide_e2e beats v4wide anchored at 1 s (every seed)"] = all(
            below(k, k.replace("e2e", "anchored")) for k in e2e)
    if e2e and team_row:
        out["21 v4wide_e2e beats the team's model at 1 s (every seed)"] = all(below(k, team_row) for k in e2e)
        out["22 v4wide_e2e beats the team's model at 3 s (every seed)"] = all(below(k, team_row, "ade3")
                                                                           for k in e2e)
    return out


def paired_ci(rep: dict, a: str, b: str) -> list:
    """The interval of mean ADE@1 s, row a minus row b (needs the raw rows kept in rep['_raw'])."""
    return clip_bootstrap(rep["_raw"][b], rep["_raw"][a], "ade1")


def results_md(rep: dict) -> str:
    hs = [f"{h:g}s" for h in HORIZONS]
    L = [f"# The conveyor benchmark: {rep['object'] or 'all objects'}, {rep['split']} "
         f"({'the team release' if rep.get('source') == 'release' else 'day'} {rep['day']})", "",
         "Generated by `python -m lrn.conveyor bench`; every number is from the json beside it. The team's "
         "NEXUS protocol on our own takes (`lrn/conveyor.py`, its docstring has the details): from each "
         "anchor a 3 s forecast; ADE@H is the mean 3-D error over the observations within H of the anchor, "
         "the mean over windows (the team's headline), in cm; the median in brackets. The target is the "
         "observed centroid (no ground truth). Intervals: 95 %, takes resampled, of the difference in mean "
         "ADE (negative: the row is better).", "",
         f"{rep['tracks']} tracks in {rep['takes']} takes ({rep['belt_moving_takes']} with the belt "
         "running); "
         f"centroid offset {rep['centroid_offset_m'] * 1e3:.1f} mm and belt speed "
         f"{rep['belt_speed_m_s']:.3f} m/s, both measured on the training day.", ""]
    if rep.get("rig_fit"):
        f = rep["rig_fit"]
        L += [f"The simulator's rig, fitted on the training day: mu {f['mu']:.3f}, rolling resistance "
              f"{f['crr']:.4f}, restitution {f['e']:.2f}, rails {f['rail'] * 1e3:+.1f} mm.", ""]
    for part in ("all", "moving", "stopped"):
        any_row = next(iter(rep["rows"].values()))[part]
        if not any_row["windows"]:
            continue
        L += [f"## {part} ({any_row['windows']} windows)", "",
              "| predictor | " + " | ".join(f"ADE {h}" for h in hs) + " |",
              "|---|" + "---|" * len(hs)]
        for name, r in rep["rows"].items():
            c = r[part]
            label = f"{name} ({r['noise']})" if r.get("noise") else name
            L.append(f"| {label} | " + " | ".join(
                f"{c[h]['ade_mean']:.2f} ({c[h]['ade_p50']:.2f})" if h in c else "-" for h in hs) + " |")
        L.append("")
    L += ["## Paired differences, all windows (cm, 95 % intervals over takes)", "",
          "| predictor | against | ADE 1 s | ADE 3 s |", "|---|---|---|---|"]
    for name, r in rep["rows"].items():
        for ref, ci in r["ci"].items():
            L.append(f"| {name} | {ref} | [{ci['ade1'][0]:+.2f}, {ci['ade1'][1]:+.2f}] | "
                     f"[{ci['ade3'][0]:+.2f}, {ci['ade3'][1]:+.2f}] |")
    if rep.get("verdicts"):
        L += ["", "## Predictions (docs/design.md, set before the test day was scored)", ""]
        L += [f"- {k}: **{'holds' if v else 'fails'}**" for k, v in rep["verdicts"].items()]
    return "\n".join(L) + "\n"


def bench(obj: str, split: str, names: list[str], publish: bool = False, source: str = "ours") -> dict:
    """source "ours": our takes of 16-23 Sep (raw centroids, the offset measured on the training day);
    "release": the team's Sept 2 release (sphere-fit centres, no offset; its own split)."""
    import json

    from .model import output_paths
    ld = load_release if source == "release" else load
    train_takes, test_takes = ld(obj, "train"), ld(obj, split)
    dz = 0.0 if source == "release" else rest_height(train_takes)
    vb = belt_speed(train_takes)
    train, test = tracks(train_takes, dz, vb), tracks(test_takes, dz, vb)
    shape = 0.0 if obj == "eggs" else 1.0
    rep = {"harness": "lrn.conveyor", "source": source, "object": obj, "split": split,
           "day": "20260902" if source == "release" else SPLITS[obj or "balls"][split],
           "centroid_offset_m": dz, "belt_speed_m_s": vb, "tracks": len(test),
           "takes": len({t.take.name for t in test}),
           "belt_moving_takes": sum(1 for tk in test_takes if tk.moving),
           "rows": {}}
    raw = {}
    for pr in predictors(names, train, shape):
        raw[pr.name] = run(pr, test)
        rep["rows"][pr.name] = summarise(raw[pr.name])
        if getattr(pr, "noise", None):
            rep["rows"][pr.name]["noise"] = pr.noise
        a = rep["rows"][pr.name]["all"]
        print(f"{pr.name:>34}: " + " | ".join(f"{h:g}s {a[f'{h:g}s']['ade_mean']:.2f}"
                                              for h in HORIZONS if f"{h:g}s" in a), flush=True)
    for name, rows in raw.items():
        rep["rows"][name]["ci"] = {ref: {k: clip_bootstrap(raw[ref], rows, k) for k in ("ade1", "ade3")}
                                   for ref in raw if ref != name and ref.startswith(REFS)}
    if _FIT:
        rep["rig_fit"] = next(iter(_FIT.values()))
    rep["_raw"] = raw
    LAST_RAW.clear()
    LAST_RAW.update(raw)                         # the windows' rows, for analyses beyond the table
    rep["verdicts"] = verdicts(rep)
    del rep["_raw"]
    tag = f"{'release_' if source == 'release' else ''}{obj or 'all'}_{split}"
    js, md = output_paths(publish, f"conveyor_{tag}")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    for k, v in rep["verdicts"].items():
        print(f"{k}: {'holds' if v else 'fails'}")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("root", type=Path)
    r = sub.add_parser("rig")
    r.add_argument("root", type=Path)
    r.add_argument("registry", type=Path, help="demo_benchmark registry/registry.csv")
    b = sub.add_parser("bench")
    b.add_argument("--object", default="balls", choices=(*SPLITS, "all"))
    b.add_argument("--split", default="val", choices=("train", "val", "test"))
    b.add_argument("--models", nargs="+", default=["hold", "const_vel", "kalman_cv", "v3", "team"])
    b.add_argument("--publish", action="store_true")
    b.add_argument("--source", default="ours", choices=("ours", "release"))
    a = ap.parse_args()
    if a.cmd == "cache":
        cache(a.root)
    elif a.cmd == "rig":
        rig(a.root, a.registry)
    else:
        bench(None if a.object == "all" else a.object, a.split, a.models, a.publish, a.source)


if __name__ == "__main__":
    main()
