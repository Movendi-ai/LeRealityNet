"""Real recordings: read a cloud take (format movendi-cloudtake-1), track what moves in it, and
score the loop without ground truth.

    python -m lrn.take PATH/TO/TAKE                    # labels as delivered
    python -m lrn.take PATH/TO/TAKE --mode motion      # no labels: what is not static
    python -m lrn.take PATH/TO/TAKE --save out/take.rrd

A take is a directory (the format is documented in docs/data_format.md):

    index.json          format, the belt region ("box"), cameras, one entry per frame (file, t_ns)
    calibration.json    per camera: intrinsics and T_world_cam (camera -> belt frame, 4 x 4)
    clouds/<t_ns>.npz   one fused cloud per instant: xyz (N, 3) float32 in the belt frame (metres,
                        z = 0 on the belt surface, +z up), cam (N,) uint8, label (N,) uint8,
                        intensity (N,) uint8 (the depth map's confidence), rgb (N, 3) uint8, t_ns

Real data has no truth, so the loop scores itself, the way a reality model is meant to: every
observation is first predicted, and the prediction is compared with it when it arrives.
  innovation   NIS of each observation against the prediction (about 3 is ordinary, 99 % gate 11.3);
  forecast     from every tracked frame, the loop continues open-loop for 0.25 s and 0.5 s and is
               compared with the observation that then arrives (this includes that observation's
               own noise);
  persistence  the object is hidden for 0.5 s mid-track; the prediction at reappearance is compared
               with the observation, and whether it falls inside the 99 % gate.
The model runs at its own 60 Hz: a 30 fps take is two predictions per observation (the unobserved
step is persistence, which the loop already does).

Frames: the simulator's belt carries bodies toward +x, ends at x_end and is centred on y = 0; a
take's belt carries them toward its own -x. Take.to_model turns the take's frame by 180 degrees
about z (MODEL_FROM_BELT, z unchanged) and centres its belt's channel on y = 0. The channel (the
guide rails' inner faces and height) comes from index.json's "belt" entry if present, else from
the static structure standing beside the belt (Take._belt_from_labels).
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .cloud import cluster
from .loop import GATE_99, Tracker
from .predict import SIGMA_OBS, ConstantVelocity, T
from .sim import FPS, S

FORMAT = "movendi-cloudtake-1"
MODEL_FROM_BELT = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
OBJECT_LABELS = (2,)       # the label of moving objects in the takes seen so far (see docs/data_format.md)
Z_MIN = 0.01               # m above the belt: lower points are belt
STATIC_VOXEL = 0.01        # m
STATIC_FRAC = 0.5          # a voxel occupied in at least this fraction of frames is static
CENTROID_SIGMA = 0.01      # m, the assumed measurement std of a raw centroid (no truth to fit it on)
MOVING = 0.05              # m/s: a track whose filtered speed is above this is "in motion", else "static"
TAKE_LABELS = {"object": 2, "belt": 1, "unknown": 0}   # what write_take() writes
BELT_LABEL = 1             # the belt surface, in the takes seen so far
RAIL_H = 0.05              # m, the guide rails' height when a take does not say (the first take: 4-8 cm)


@dataclass
class TakeFrame:
    t_ns: int
    xyz: np.ndarray                    # (N, 3) float32, belt frame
    cam: np.ndarray                    # (N,) uint8
    label: np.ndarray | None = None    # (N,) uint8
    confidence: np.ndarray | None = None
    rgb: np.ndarray | None = None


class Take:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.index = json.loads((self.path / "index.json").read_text())
        if self.index.get("format") != FORMAT:
            raise ValueError(f"{self.path}: format {self.index.get('format')!r}, expected {FORMAT!r}")
        self.entries = self.index["frames"]
        self.t_ns = np.array([e["t_ns"] for e in self.entries], np.int64)
        cal = self.index.get("cameras") or json.loads((self.path / "calibration.json").read_text())["cameras"]
        # camera index in the clouds' `cam` column -> its position in the belt frame
        self.serials = self.index.get("clouds", {}).get("cameras") or list(cal)
        self.cam_pos = np.zeros((len(cal), 3), np.float32)
        for serial, c in cal.items():
            i = c.get("id", self.serials.index(serial) if serial in self.serials else None)
            self.cam_pos[i] = np.asarray(c["T_world_cam"], np.float64)[:3, 3]
        box = self.index.get("box")
        self.box = None if box is None else (np.asarray(box["box_to_belt"], np.float64),
                                             np.asarray(box["min"]), np.asarray(box["max"]))
        belt = self.index.get("belt") or self._belt_from_labels()
        self.belt_y0 = float(belt["y0"])                   # the belt's centre, model frame (m)
        self.belt_half = float(belt["half_width"])
        self.rails = bool(belt.get("rails", True))
        self.rail_h = float(belt.get("rail_h", RAIL_H)) if self.rails else 0.0

    def _belt_from_labels(self) -> dict:
        """The belt's channel, model frame: the guide rails' inner faces from the static structure
        standing 1-10 cm above the belt on either side of it (every label but the belt's and the
        objects'), their height from the same points; without such structure, the belt-labelled
        points' extent and no rails."""
        for i in range(min(len(self), 10)):
            fr = self.frame(i)
            if fr.label is None or (fr.label == BELT_LABEL).sum() < 500:
                continue
            P = fr.xyz @ MODEL_FROM_BELT.T
            yb = P[fr.label == BELT_LABEL, 1]
            lo, hi = np.percentile(yb, [1, 99])
            c = (lo + hi) / 2
            st = ~np.isin(fr.label, list(OBJECT_LABELS) + [BELT_LABEL])
            near = st & (P[:, 2] > 0.01) & (P[:, 2] < 0.1) & (P[:, 1] > lo - 0.05) & (P[:, 1] < hi + 0.05)
            if self.box is not None:
                near &= self.in_box(fr.xyz) | (np.abs(P[:, 0]) < 0.6)
            yl, yr = P[near & (P[:, 1] < c), 1], P[near & (P[:, 1] > c), 1]
            if len(yl) > 200 and len(yr) > 200:
                left, right = np.percentile(yl, 98), np.percentile(yr, 2)
                zs = P[near & ((np.abs(P[:, 1] - left) < 0.02) | (np.abs(P[:, 1] - right) < 0.02)), 2]
                return {"y0": (left + right) / 2, "half_width": (right - left) / 2,
                        "rail_h": float(np.clip(np.percentile(zs, 90), 0.02, 0.1)) if len(zs) else RAIL_H}
            return {"y0": c, "half_width": (hi - lo) / 2, "rails": False}
        return {"y0": 0.0, "half_width": 0.0, "rails": False}

    def to_model(self, xyz: np.ndarray) -> np.ndarray:
        """Belt frame -> the model's frame (turned 180 degrees about z, belt centred on y = 0)."""
        return (np.asarray(xyz) @ MODEL_FROM_BELT.T - np.array([0.0, self.belt_y0, 0.0])).astype(np.float32)

    def from_model(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x) + np.array([0.0, self.belt_y0, 0.0])) @ MODEL_FROM_BELT).astype(np.float32)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def fps(self) -> float:
        return 1e9 / float(np.median(np.diff(self.t_ns))) if len(self) > 1 else 30.0

    def frame(self, i: int) -> TakeFrame:
        z = np.load(self.path / self.entries[i]["file"])
        get = lambda k: z[k] if k in z.files else None                              # noqa: E731
        return TakeFrame(int(z["t_ns"]) if "t_ns" in z.files else int(self.t_ns[i]), z["xyz"],
                         z["cam"], get("label"), get("intensity"), get("rgb"))

    def in_box(self, xyz: np.ndarray) -> np.ndarray:
        """Points inside the belt region (all True if the take has none)."""
        if self.box is None:
            return np.ones(len(xyz), bool)
        m, lo, hi = self.box
        local = (xyz - m[:3, 3]) @ m[:3, :3]                  # belt -> box frame
        return np.all((local >= lo) & (local <= hi), axis=1)


def voxel_codes(xyz: np.ndarray, voxel: float) -> np.ndarray:
    k = np.floor(xyz / voxel).astype(np.int64) + 2 ** 20
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def static_map(take: Take, voxel: float = STATIC_VOXEL, frac: float = STATIC_FRAC,
               step: int = 2) -> np.ndarray:
    """Voxels occupied in at least `frac` of the frames (sorted codes): the scene's static part."""
    counts: dict[int, int] = {}
    used = range(0, len(take), step)
    for i in used:
        for c in np.unique(voxel_codes(take.frame(i).xyz, voxel)):
            counts[c] = counts.get(c, 0) + 1
    need = frac * len(used)
    return np.array(sorted(c for c, n in counts.items() if n >= need), np.int64)


def dilate(codes: np.ndarray) -> np.ndarray:
    """The static set grown by one voxel in every direction (stereo edges wander by about a voxel)."""
    offs = [(dx << 42) + (dy << 21) + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    return np.unique(np.concatenate([codes + o for o in offs]))


def foreground(take: Take, fr: TakeFrame, mode: str, static: np.ndarray | None) -> np.ndarray:
    """Mask of the points that belong to moving objects: by the delivered labels, or by motion
    (inside the belt region, above the belt, not in a static voxel)."""
    if mode == "labels":
        return np.isin(fr.label, OBJECT_LABELS)
    keep = take.in_box(fr.xyz) & (fr.xyz[:, 2] > Z_MIN)
    return keep & ~np.isin(voxel_codes(fr.xyz, STATIC_VOXEL), static)


def measure(take: Take, mode: str, obs_net=None, min_points: int = 30, seed: int = 0,
            samples: int = 16) -> dict:
    """Per frame: the largest foreground cluster's centroid (model frame), its extent, the learned
    measurement (PointObsNet or ObjectNet, if given) with its variance, averaged over `samples`
    random point subsets (the encoder reads 128 points; on real clouds one subset jitters)."""
    from .pointenc import object_features
    rng = np.random.default_rng(seed)
    static = dilate(static_map(take)) if mode == "motion" else None
    n = len(take)
    out = {k: np.zeros((n, 3), np.float32) for k in ("centroid", "extent", "learned", "var")}
    out["seen"] = np.zeros(n, bool)
    out["n_points"] = np.zeros(n, int)
    out["static_frac"] = np.zeros(n, np.float32)
    out["p_sphere"] = np.full(n, np.nan, np.float32)
    out["learned_extent"] = np.zeros((n, 3), np.float32)
    cams = [type("Cam", (), {"position": tuple(p)}) for p in take.to_model(take.cam_pos)]
    for i in range(n):
        fr = take.frame(i)
        fg = foreground(take, fr, mode, static)
        if static is not None:
            box = take.in_box(fr.xyz) & (fr.xyz[:, 2] > Z_MIN)
            out["static_frac"][i] = 1 - fg.sum() / max(box.sum(), 1)
        P = take.to_model(fr.xyz[fg])
        C = fr.cam[fg]
        groups = [g for g in cluster(P, radius=0.02, min_points=min_points)] if len(P) else []
        if not groups:
            continue
        g = max(groups, key=len)
        p = P[g]
        out["seen"][i] = True
        out["n_points"][i] = len(g)
        out["centroid"][i] = p.mean(0)
        out["extent"][i] = (np.percentile(p, 98, 0) - np.percentile(p, 2, 0)) / 2
        if obs_net is not None:
            fs = [object_features(p, C[g], cams, rng) for _ in range(samples)]
            c = fs[0][2]                                     # the centroid (the same for every subset)
            with torch.no_grad():
                o = obs_net(torch.from_numpy(np.stack([f[0] for f in fs])),
                            torch.from_numpy(np.stack([f[1] for f in fs])))
            o = {k: v.mean(0, keepdim=True) for k, v in o.items()} if isinstance(o, dict) else \
                tuple(v.mean(0, keepdim=True) for v in o)
            if isinstance(o, dict):                          # ObjectNet (world v1): also the kind
                dp, sig = o["dp"], o["sigma"]
                out["p_sphere"][i] = torch.sigmoid(o["sphere_logit"])[0].item()
                out["learned_extent"][i] = o["extent"][0].numpy()
            else:                                            # PointObsNet
                dp, sig, _ = o
            out["learned"][i] = c + dp[0].numpy()
            out["var"][i] = sig[0].numpy() ** 2
    return out


def scene_vector(extent: np.ndarray, x_end: float, z_floor: float = -0.5, shape: float = 0.0,
                 rail_w: float = 0.0, rail_h: float = 0.0) -> torch.Tensor:
    """The geometry the process model reads (the simulator's scene columns; physics left at zero:
    the model infers it). shape 1: a sphere, its radius the mean half-extent. rail_w, rail_h: guide
    rails at y = +-rail_w (model frame), 0 for none."""
    sc = np.zeros((1, len(S)), np.float32)
    sc[0, S["x_end"]], sc[0, S["z_floor"]] = x_end, z_floor
    ext = np.full(3, np.mean(extent)) if shape == 1 else np.asarray(extent)
    sc[0, [S["hx"], S["hy"], S["hz"]]] = np.clip(ext, 0.01, 0.04)
    sc[0, S["shape"]] = shape
    sc[0, S["rail_w"]], sc[0, S["rail_h"]] = rail_w, rail_h
    return torch.from_numpy(sc)


def _clone(trk: Tracker) -> Tracker:
    c = copy.copy(trk)
    for k, v in vars(trk).items():
        if isinstance(v, torch.Tensor):
            setattr(c, k, v.clone())
    return c


def track(z: np.ndarray, R: np.ndarray, seen: np.ndarray, pred, kw: dict, scene: torch.Tensor,
          sub: int, hide: tuple[int, int] | None = None, horizons=(0.25, 0.5)) -> dict:
    """Run the loop over the take's frames (sub model steps per frame) from the first observation."""
    first = int(np.flatnonzero(seen)[0])
    last = int(np.flatnonzero(seen)[-1])
    zt, Rt = torch.from_numpy(z), torch.from_numpy(R)
    trk = Tracker(pred, zt[first][None, None].expand(1, T, 3).clone(), scene, **kw)
    trk.reset(torch.tensor([0]), zt[first][None], Rt[first][None])       # velocity unknown
    hs = [round(h * FPS / sub) for h in horizons]                        # in frames of the take
    nis, fc_err, states, est = [], {h: [] for h in horizons}, [], np.full((len(z), 3), np.nan, np.float32)
    reappear = None
    with torch.no_grad():
        for f in range(first + 1, last + 1):
            for k in range(sub):
                trk.predict()
                if k < sub - 1:                    # a model step between two frames: unobserved
                    trk.correct(trk.p, torch.tensor([False]))
            obs = bool(seen[f]) and not (hide and hide[0] <= f < hide[1])
            if hide and f == hide[1] and seen[f]:
                e = (trk.p[0] - zt[f]).norm().item()
                reappear = {"err_mm": e * 1e3, "in_gate": trk.nis(zt[f][None], Rt[f][None]).item() < GATE_99}
            if obs:
                nis.append(trk.nis(zt[f][None], Rt[f][None]).item())
            trk.correct(zt[f][None], torch.tensor([obs]), Rt[f][None])
            est[f] = trk.p[0].numpy()
            states.append(trk.v[0].norm().item() > MOVING)
            if obs and f - first >= 10 and not hide:                      # settled: forecast from here
                for h, hf in zip(horizons, hs, strict=True):
                    if f + hf <= last and seen[f + hf]:
                        c = _clone(trk)
                        for _ in range(hf * sub):
                            c.predict()
                            c.correct(c.p, torch.tensor([False]))
                        fc_err[h].append((c.p[0] - zt[f + hf]).norm().item())
    nis = np.asarray(nis)
    out = {"frames_tracked": last - first + 1, "nis_p50": float(np.median(nis)),
           "nis_over_gate": float((nis > GATE_99).mean()),
           "moving_frac": float(np.mean(states)), "estimate": est}
    for h in horizons:
        e = np.asarray(fc_err[h])
        if len(e):
            out[f"forecast_{h:g}s_p50_mm"] = float(np.median(e)) * 1e3
            out[f"forecast_{h:g}s_p90_mm"] = float(np.quantile(e, 0.9)) * 1e3
        out[f"forecast_errors_{h:g}"] = e.tolist()                   # m, one per forecast start
    if reappear:
        out["reappear"] = reappear
    return out


def evaluate(take: Take, meas: dict, x_end: float, shape: float = 0.0, extra: list[str] | None = None
             ) -> list[dict]:
    """extra: more process-model checkpoints (a shape-aware one is told `shape`)."""
    from .model import V21, default_checkpoint, load
    sub = max(1, round(FPS / take.fps))
    seen = meas["seen"]
    ext = np.median(meas["extent"][seen], 0)
    scene = scene_vector(ext, x_end, shape=shape, rail_w=take.belt_half if take.rails else 0.0,
                         rail_h=take.rail_h)
    first, last = np.flatnonzero(seen)[[0, -1]]
    mid = (first + last) // 2
    hide = (mid - round(0.25 * take.fps), mid + round(0.25 * take.fps))
    models = {"constant velocity": (ConstantVelocity(), {"q_scale": 1.0, "sigma_a": 10.0}),
              "v2.1": (load(V21, torch.device("cpu")), {"q_scale": 2.0, "sigma_a": 1.0}),
              "v3": (load(default_checkpoint(), torch.device("cpu")), {"q_scale": 2.0, "sigma_a": 1.0})}
    for path in extra or []:
        models[Path(path).stem] = (load(path, torch.device("cpu")), {"q_scale": 2.0, "sigma_a": 1.0})
    sources = {"centroid": (meas["centroid"], np.full_like(meas["centroid"], CENTROID_SIGMA ** 2))}
    if meas["var"].any():
        label = "ObjectNet" if not np.isnan(meas["p_sphere"]).all() else "PointObsNet"
        sources[label] = (meas["learned"], np.maximum(meas["var"], SIGMA_OBS ** 2))
    rows = []
    for src, (z, R) in sources.items():
        for name, (pred, kw) in models.items():
            r = track(z, R, seen, pred, kw, scene, sub)
            rh = track(z, R, seen, pred, kw, scene, sub, hide=hide)
            r["reappear"] = rh.get("reappear")
            rows.append({"measurement": src, "process_model": name, **r})
    return rows


def write_take(path: str | Path, frames: list[TakeFrame], cam_positions: np.ndarray,
               fps: float = 60.0, belt: dict | None = None) -> Path:
    """Write frames as a movendi-cloudtake-1 take (used by the tests, and to export simulated scenes
    in the partners' format). Positions are in the belt frame; cameras are given by their position
    only (identity rotation)."""
    path = Path(path)
    (path / "clouds").mkdir(parents=True, exist_ok=True)
    entries = []
    for fr in frames:
        name = f"clouds/{fr.t_ns}.npz"
        n = len(fr.xyz)
        np.savez(path / name, xyz=fr.xyz.astype(np.float32), cam=fr.cam.astype(np.uint8),
                 label=(fr.label if fr.label is not None else np.zeros(n)).astype(np.uint8),
                 intensity=(fr.confidence if fr.confidence is not None else np.full(n, 255)).astype(np.uint8),
                 rgb=(fr.rgb if fr.rgb is not None else np.full((n, 3), 128)).astype(np.uint8),
                 t_ns=np.int64(fr.t_ns))
        entries.append({"file": name, "n_points": n, "t_ns": int(fr.t_ns)})
    cams = {}
    for i, p in enumerate(cam_positions):
        m = np.eye(4)
        m[:3, 3] = p
        cams[f"cam{i}"] = {"id": i, "T_world_cam": m.tolist()}
    idx = {"format": FORMAT, "units": "metres, belt frame: z = 0 on the belt surface, +z up",
           "frames": entries, "cameras": cams, "clouds": {"cameras": list(cams), "frames": len(frames)},
           "fps": fps}
    if belt is not None:
        idx["belt"] = belt
    (path / "index.json").write_text(json.dumps(idx, indent=1))
    return path


def export_sim(ep, group: int, path: str | Path, k: int = 4, frames: range | None = None,
               seed: int = 0) -> Path:
    """Render a simulated scene with the stereo rig of lrn/cloud.py and write it as a take (the
    take's frame: the simulator's turned by 180 degrees about z; bodies labelled "object", the belt
    top "belt", everything else "unknown"; the belt and its rails in index.json's "belt" entry)."""
    from .cloud import BELT, BELT_HALF_W, default_rig, render_scene
    from .sim import DT
    rig = default_rig()
    seq = render_scene(ep, group, k, frames=frames, cams=rig, seed=seed)
    out = []
    frames = frames or range(ep.pos.shape[1])
    for f, fr in zip(frames, seq.frames, strict=True):
        lab = np.where(fr.labels >= 0, TAKE_LABELS["object"],
                       np.where(fr.labels == BELT, TAKE_LABELS["belt"], TAKE_LABELS["unknown"]))
        out.append(TakeFrame(int(round(f * DT * 1e9)), fr.points @ MODEL_FROM_BELT.T, fr.camera, lab))
    cams = np.stack([MODEL_FROM_BELT @ np.asarray(c.position, np.float32) for c in rig])
    rw, rh = seq.meta["rails"]
    belt = {"y0": 0.0, "half_width": rw if rw > 0 else BELT_HALF_W, "rails": bool(rw > 0), "rail_h": rh}
    return write_take(path, out, cams, fps=1 / (DT * frames.step), belt=belt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--mode", choices=("labels", "motion"), default="labels")
    ap.add_argument("--x-end", type=float, default=0.75,
                    help="where the belt ends along the model's +x (the take's -x), m")
    ap.add_argument("--save", help="write a Rerun recording")
    ap.add_argument("--shape", choices=("box", "sphere", "auto"), default="box",
                    help="the object's kind, for shape-aware process models (world v1); auto: "
                         "ObjectNet's kind head")
    ap.add_argument("--object-net", help="an ObjectNet checkpoint (lrn/objects.py) as the measurement model")
    ap.add_argument("--models", nargs="*", help="more process-model checkpoints to score")
    a = ap.parse_args()
    from .attend import load_obs_net
    take = Take(a.take)
    print(f"{take.path.name}: {len(take)} frames at {take.fps:.1f} fps, {len(take.cam_pos)} cameras",
          flush=True)
    obs_net = load_obs_net()
    if a.object_net:                                         # world v1's measurement model
        from .objects import ObjectNet
        obs_net = ObjectNet()
        obs_net.load_state_dict(torch.load(a.object_net, map_location="cpu", weights_only=True)["state"])
        obs_net.eval()
    meas = measure(take, a.mode, obs_net)
    if a.shape == "auto":
        if np.isnan(meas["p_sphere"]).all():
            raise SystemExit("--shape auto needs --object-net (its kind head)")
        a.shape = "sphere" if np.nanmedian(meas["p_sphere"]) > 0.5 else "box"
        print(f"kind: P(sphere) median {np.nanmedian(meas['p_sphere']):.2f} -> {a.shape}")
    seen = meas["seen"]
    print(f"object seen in {seen.sum()} frames ({np.flatnonzero(seen)[[0, -1]]}), points p50 "
          f"{np.median(meas['n_points'][seen]):.0f}, extent (half, m) "
          f"{np.median(meas['extent'][seen], 0).round(3)}")
    rows = evaluate(take, meas, a.x_end, {"box": 0.0, "sphere": 1.0}[a.shape], a.models)
    for r in rows:
        print(f"{r['measurement']:>12s} {r['process_model']:>18s}  NIS p50 {r['nis_p50']:6.2f} over gate "
              f"{r['nis_over_gate']:.3f}  forecast 0.25 s "
              f"{r.get('forecast_0.25s_p50_mm', float('nan')):6.1f} mm"
              f"  0.5 s {r.get('forecast_0.5s_p50_mm', float('nan')):6.1f} mm (p90 "
              f"{r.get('forecast_0.5s_p90_mm', float('nan')):6.1f})  moving {r['moving_frac']:.2f}  "
              f"reappear after 0.5 s {r['reappear']['err_mm'] if r['reappear'] else float('nan'):6.1f} mm "
              f"in gate {r['reappear']['in_gate'] if r['reappear'] else '-'}", flush=True)
    from .model import output_paths
    js, _ = output_paths(False, "take")
    js.write_text(json.dumps({"harness": "lrn.take", "take": take.path.name, "mode": a.mode,
                              "frames_seen": int(seen.sum()),
                              "rows": [{k: v for k, v in r.items()
                                        if k != "estimate" and not k.startswith("forecast_errors")}
                                       for r in rows]},
                             indent=1))
    print(f"-> {js}")
    if a.save:
        save_rerun(take, meas, rows, a.save, a.shape)


def save_rerun(take: Take, meas: dict, rows: list[dict], path: str, shape: str = "box") -> None:
    import rerun as rr
    rr.init("lerealitynet_take")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rr.save(path)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    best = next(r for r in rows if r["process_model"] == "v3" and r["measurement"] != "centroid")
    ext = np.median(meas["extent"][meas["seen"]], 0)
    for i in range(len(take)):
        fr = take.frame(i)
        rr.set_time("frame", sequence=i)
        obj = np.isin(fr.label, OBJECT_LABELS) if fr.label is not None else np.zeros(len(fr.xyz), bool)
        keep = obj | (take.in_box(fr.xyz) & (np.arange(len(fr.xyz)) % 4 == 0))   # a lighter recording
        rr.log("world/points", rr.Points3D(fr.xyz[keep], colors=fr.rgb[keep] if fr.rgb is not None else None,
                                           radii=0.0015))
        shown = rr.Ellipsoids3D if shape == "sphere" else rr.Boxes3D
        size = [(float(np.mean(ext)),) * 3] if shape == "sphere" else [ext]
        if meas["seen"][i]:
            rr.log("world/measured", shown(centers=[take.from_model(meas["learned"][i])],
                                           half_sizes=size, colors=[(255, 255, 255)]))
        if np.isfinite(best["estimate"][i]).all():
            rr.log("world/belief", shown(centers=[take.from_model(best["estimate"][i])],
                                         half_sizes=size, colors=[(42, 120, 214)]))
    print(f"-> {path}  (open with: rerun {path})")


if __name__ == "__main__":
    main()
