"""Point-cloud observations: what two stereo depth cameras would see of the simulated world.

The simulator gives exact box poses. A real rig gives a point cloud: only the faces a camera can
see, occluded by other boxes and by the belt, with depth noise that grows with distance, and
missing pixels. This module renders that, so everything downstream (a classical frontend, a
learned point encoder, attributes, motion states) can be built and scored against exact truth
before real captures arrive, and real captures can then use the same interface.

Rendering: every pixel ray of each camera is intersected with the boxes (axis-aligned: the world
has no rotation yet), the belt top, the belt's end face and the floor; the nearest hit is kept.
Stereo noise: sigma_z = z^2 sigma_d / (f B), with the focal length f of a real-resolution sensor even
though fewer rays are cast (a subsampled image), disparity noise sigma_d and baseline B.

Labels: each point keeps its true source: body index (0..k-1), or BELT (top), BELT_SIDE (the belt
block's side faces), END_FACE, FLOOR.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sim import Episodes, S

BELT, END_FACE, FLOOR, BELT_SIDE, RAIL = -1, -2, -3, -4, -5
RAIL_T = 0.01                # m, guide rail thickness (world v1)
BELT_HALF_W = 0.4            # m, visible half width of the belt
FLOOR_HALF_W = 1.5           # m
FLOOR_LEN = 3.0              # m past the belt end
BELT_START = -2.0            # m, where the visible belt begins
MAX_RANGE = 6.0              # m


@dataclass
class StereoCamera:
    """A pinhole depth camera. Positions in the world frame (z up)."""
    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    hfov_deg: float = 90.0
    width: int = 128                 # rays cast per row (a subsampled image)
    height: int = 96
    f_nominal: float = 640.0         # px, the real sensor's focal length (sets the stereo noise)
    baseline: float = 0.12           # m
    sigma_disp: float = 0.2          # px, disparity noise
    dropout: float = 0.05            # fraction of pixels with no depth

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """-> origin (3,), unit directions (H*W, 3) in the world frame."""
        o = np.asarray(self.position, float)
        fwd = np.asarray(self.look_at, float) - o
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        tx = np.tan(np.radians(self.hfov_deg) / 2)
        ty = tx * self.height / self.width
        u = (np.arange(self.width) + 0.5) / self.width * 2 - 1
        v = (np.arange(self.height) + 0.5) / self.height * 2 - 1
        uu, vv = np.meshgrid(u * tx, -v * ty)
        d = fwd[None] + uu.reshape(-1, 1) * right[None] + vv.reshape(-1, 1) * up[None]
        return o, d / np.linalg.norm(d, axis=1, keepdims=True)

    def sigma_z(self, z: np.ndarray) -> np.ndarray:
        return z * z * self.sigma_disp / (self.f_nominal * self.baseline)


def default_rig() -> list[StereoCamera]:
    """Two stereo cameras on either side of the belt, about 1.4 m from its end region, 70 degrees
    field of view, 320 x 240 rays each: about 6 mm between rays and 5 mm depth noise there."""
    return [StereoCamera(position=(-0.4, -1.0, 1.0), look_at=(0.4, 0.0, -0.1), hfov_deg=70.0,
                         width=320, height=240),
            StereoCamera(position=(1.2, 1.0, 1.0), look_at=(0.4, 0.0, -0.1), hfov_deg=70.0,
                         width=320, height=240)]


def _ray_box(o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Slab test. o (3,), d (R, 3), lo/hi (K, 3) -> entry distance (K, R), inf where missed."""
    inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)                    # (R, 3)
    t1 = (lo[:, None, :] - o) * inv[None]                                 # (K, R, 3)
    t2 = (hi[:, None, :] - o) * inv[None]
    tmin = np.minimum(t1, t2).max(-1)
    tmax = np.maximum(t1, t2).min(-1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1e-6)
    return np.where(hit, tmin, np.inf)


def _ray_obox(o: np.ndarray, d: np.ndarray, c: np.ndarray, half: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Boxes turned by yaw about z. o (3,), d (R, 3), c/half (K, 3), yaw (K,) -> (K, R)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot = np.zeros((len(c), 3, 3))                       # world -> box frame: R_z(-yaw)
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = cy, sy, -sy, cy, 1.0
    ol = np.einsum("kij,kj->ki", rot, o[None] - c)       # (K, 3)
    dl = np.einsum("kij,rj->kri", rot, d)                # (K, R, 3)
    inv = 1.0 / np.where(np.abs(dl) < 1e-12, 1e-12, dl)
    t1 = (-half[:, None] - ol[:, None]) * inv
    t2 = (half[:, None] - ol[:, None]) * inv
    tmin = np.minimum(t1, t2).max(-1)
    tmax = np.maximum(t1, t2).min(-1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1e-6)
    return np.where(hit, tmin, np.inf)


def _ray_sphere(o: np.ndarray, d: np.ndarray, c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Spheres. o (3,), d (R, 3) unit, c (K, 3), r (K,) -> nearest entry distance (K, R)."""
    oc = o[None] - c                                     # (K, 3)
    b = d @ oc.T                                         # (R, K)
    cc = (oc * oc).sum(1) - r * r
    disc = b * b - cc[None]
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    return np.where((disc >= 0) & (t > 1e-6), t, np.inf).T


def render_frame(cams: list[StereoCamera], centers: np.ndarray, half: np.ndarray, x_end: float,
                 z_floor: float, rng: np.random.Generator, yaw: np.ndarray | None = None,
                 shape: np.ndarray | None = None, rails: tuple[float, float] | None = None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One instant. centers, half (k, 3); yaw (k,) box headings, shape (k,) 0 box / 1 sphere of
    radius half[:, 2] (world v1; default: axis-aligned boxes); rails (half-width, height): guide
    rails along the belt (world v1). -> points (M, 3), labels (M,), camera id (M,)."""
    pts, labs, cids = [], [], []
    k = len(centers)
    yaw = np.zeros(k) if yaw is None else np.asarray(yaw, float)
    sph = np.zeros(k, bool) if shape is None else np.asarray(shape) == 1
    sup_lo = np.array([[BELT_START, -BELT_HALF_W, z_floor],          # belt block (top at 0)
                       [x_end, -FLOOR_HALF_W, z_floor - 0.001]])      # floor (a 1 mm slab)
    sup_hi = np.array([[x_end, BELT_HALF_W, 0.0],
                       [x_end + FLOOR_LEN, FLOOR_HALF_W, z_floor]])
    if rails is not None and rails[0] > 0:
        rw, rh = rails
        sup_lo = np.concatenate([sup_lo, [[BELT_START, rw, 0.0], [BELT_START, -rw - RAIL_T, 0.0]]])
        sup_hi = np.concatenate([sup_hi, [[x_end, rw + RAIL_T, rh], [x_end, -rw, rh]]])
    for ci, cam in enumerate(cams):
        o, d = cam.rays()
        tb = np.full((k, len(d)), np.inf)
        if (~sph).any():
            tb[~sph] = _ray_obox(o, d, centers[~sph], half[~sph], yaw[~sph])
        if sph.any():
            tb[sph] = _ray_sphere(o, d, centers[sph], half[sph, 2])
        t = np.concatenate([tb, _ray_box(o, d, sup_lo, sup_hi)])            # (k + 2, R)
        which = t.argmin(0)
        dist = t.min(0)
        ok = np.isfinite(dist) & (dist < MAX_RANGE) & (rng.random(len(d)) > cam.dropout)
        dist, which, d = dist[ok], which[ok], d[ok]
        p = o + d * dist[:, None]
        lab = np.where(which < k, which, 0)
        # the belt block: its top (z ~ 0) is the belt, its +x face is the end face
        on_block = which == k
        side = np.abs(np.abs(p[:, 1]) - BELT_HALF_W) < 1e-6
        face = np.abs(p[:, 0] - x_end) < 1e-6
        lab = np.where(on_block, np.where(face, END_FACE, np.where(side, BELT_SIDE, BELT)), lab)
        lab = np.where(which == k + 1, FLOOR, lab)
        lab = np.where(which >= k + 2, RAIL, lab)
        depth = dist * (d @ ((np.asarray(cam.look_at) - o) / np.linalg.norm(np.asarray(cam.look_at) - o)))
        noisy = dist + rng.normal(0.0, 1.0, len(dist)) * cam.sigma_z(depth)   # noise along the ray
        pts.append(o + d * noisy[:, None])
        labs.append(lab)
        cids.append(np.full(len(dist), ci))
    return (np.concatenate(pts).astype(np.float32), np.concatenate(labs).astype(np.int16),
            np.concatenate(cids).astype(np.int8))


@dataclass
class CloudFrame:
    t: float                                  # s
    points: np.ndarray                        # (M, 3) float32, world frame
    labels: np.ndarray | None = None          # (M,) int16 truth (synthetic only)
    camera: np.ndarray | None = None          # (M,) int8


@dataclass
class CloudSequence:
    """What a real capture reduces to: timestamped point clouds in one world frame (z up), plus the
    visible support geometry. Synthetic sequences also carry the truth."""
    frames: list[CloudFrame]
    x_end: float
    z_floor: float
    truth_pos: np.ndarray | None = None       # (k, F, 3) box centres
    truth_half: np.ndarray | None = None      # (k, 3)
    meta: dict = field(default_factory=dict)


def render_scene(ep: Episodes, group: int, k: int, frames: range | None = None,
                 cams: list[StereoCamera] | None = None, seed: int = 0) -> CloudSequence:
    """Render scene `group` of a simulate_groups() episode set (rows group*k .. group*k+k-1)."""
    from .sim import DT
    cams = cams or default_rig()
    ids = list(range(group * k, group * k + k))
    sc = ep.scene[ids[0]]
    half = ep.scene[ids][:, [S["hx"], S["hy"], S["hz"]]]
    frames = frames or range(ep.pos.shape[1])
    rng = np.random.default_rng(seed)
    out = []
    shape = ep.scene[ids][:, S["shape"]]
    rails = (float(sc[S["rail_w"]]), float(sc[S["rail_h"]]))
    for f in frames:
        yaw = ep.yaw[ids, f] if ep.yaw is not None else None
        p, lab, cid = render_frame(cams, ep.pos[ids, f], half, float(sc[S["x_end"]]),
                                   float(sc[S["z_floor"]]), rng, yaw, shape, rails)
        out.append(CloudFrame(t=f * DT, points=p, labels=lab, camera=cid))
    return CloudSequence(out, float(sc[S["x_end"]]), float(sc[S["z_floor"]]),
                         ep.pos[ids][:, list(frames)], half, {"cameras": [c.__dict__ for c in cams],
                                                              "rails": rails})


# --- a classical frontend: the baseline a learned point encoder has to beat --------------------

def support_tolerance(frame: CloudFrame, cams: list[StereoCamera] | None, k_sigma: float = 3.0,
                      floor_tol: float = 0.015) -> np.ndarray | float:
    """Per-point tolerance for support removal: k_sigma times the stereo noise at the point's range
    from the camera that saw it (at least floor_tol). Without camera ids, a constant."""
    if cams is None or frame.camera is None:
        return floor_tol
    tol = np.full(len(frame.points), floor_tol, np.float32)
    for ci, cam in enumerate(cams):
        m = frame.camera == ci
        rng_ = np.linalg.norm(frame.points[m] - np.asarray(cam.position), axis=1)
        tol[m] = np.maximum(floor_tol, k_sigma * cam.sigma_z(rng_))
    return tol


def remove_support(points: np.ndarray, x_end: float, z_floor: float, tol=0.015,
                   rails: tuple[float, float] | None = None) -> np.ndarray:
    """Mask of points NOT on the known support surfaces (belt top, end face, floor, guide rails),
    within tol (a float, or one tolerance per point)."""
    on_belt = (points[:, 0] < x_end + tol) & (np.abs(points[:, 2]) < tol)
    on_face = (np.abs(points[:, 0] - x_end) < tol) & (points[:, 2] < tol)
    on_floor = (points[:, 0] > x_end - tol) & (np.abs(points[:, 2] - z_floor) < tol)
    on_side = (points[:, 0] < x_end + tol) & (np.abs(np.abs(points[:, 1]) - BELT_HALF_W) < tol) \
        & (points[:, 2] < tol)
    on_start = (np.abs(points[:, 0] - BELT_START) < tol) & (points[:, 2] < tol)
    below = points[:, 2] < z_floor - tol
    on_rail = np.zeros(len(points), bool)
    if rails is not None and rails[0] > 0:
        rw, rh = rails
        ay = np.abs(points[:, 1])
        on_rail = (points[:, 0] < x_end + tol) & (ay > rw - tol) & (ay < rw + RAIL_T + tol) \
            & (points[:, 2] < rh + tol)
    return ~(on_belt | on_face | on_floor | on_side | on_start | below | on_rail)


def cluster(points: np.ndarray, radius: float = 0.03, min_points: int = 8) -> list[np.ndarray]:
    """Connected components of occupied voxels of size `radius` (26-neighbourhood): single linkage
    at about the voxel scale, O(n log n). -> list of point-index arrays."""
    n = len(points)
    if n == 0:
        return []
    key = np.floor(points / radius).astype(np.int64)
    key -= key.min(0)
    dims = key.max(0) + 3
    code = (key[:, 0] + 1) * dims[1] * dims[2] + (key[:, 1] + 1) * dims[2] + (key[:, 2] + 1)
    vox, inv = np.unique(code, return_inverse=True)
    parent = np.arange(len(vox))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if (dx, dy, dz) > (0, 0, 0)]
    for dx, dy, dz in offs:
        nb = vox + dx * dims[1] * dims[2] + dy * dims[2] + dz
        pos = np.searchsorted(vox, nb)
        pos = np.minimum(pos, len(vox) - 1)
        hit = np.flatnonzero(vox[pos] == nb)
        for a, b in zip(hit, pos[hit], strict=True):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(len(vox))])
    comp = roots[inv]
    groups = [np.flatnonzero(comp == c) for c in np.unique(comp)]
    return [g for g in groups if len(g) >= min_points]


@dataclass
class Detection:
    centroid: np.ndarray      # (3,)
    extent: np.ndarray        # (3,) half extents (axis-aligned bounding box of the points)
    n_points: int
    truth: int                # majority truth label (synthetic only; -99 if unknown)


def detect(frame: CloudFrame, x_end: float, z_floor: float,
           cams: list[StereoCamera] | None = None) -> list[Detection]:
    keep = remove_support(frame.points, x_end, z_floor, support_tolerance(frame, cams))
    pts = frame.points[keep]
    lab = frame.labels[keep] if frame.labels is not None else None
    out = []
    for g in cluster(pts):
        p = pts[g]
        truth = -99
        if lab is not None:
            vals, cnt = np.unique(lab[g], return_counts=True)
            truth = int(vals[cnt.argmax()])
        out.append(Detection(p.mean(0), (p.max(0) - p.min(0)) / 2, len(g), truth))
    return out


def frontend_stats(ep: Episodes, k: int, scenes: range, step: int = 4) -> dict:
    """The classical frontend on rendered scenes: detection rate, merges (one cluster, two bodies
    with at least 20 % of its points each) and centroid bias against the true box centre."""
    bias, det, merged, npts, false_det = [], [], 0, [], 0
    cams = default_rig()
    for g in scenes:
        seq = render_scene(ep, g, k, frames=range(32, ep.pos.shape[1], step), cams=cams, seed=g)
        for j, fr in enumerate(seq.frames):
            keep = remove_support(fr.points, seq.x_end, seq.z_floor, support_tolerance(fr, cams))
            lab = fr.labels[keep]
            found = set()
            for gidx in cluster(fr.points[keep]):
                vals, cnt = np.unique(lab[gidx], return_counts=True)
                bodies = vals[(vals >= 0) & (cnt >= 0.2 * len(gidx))]
                if len(bodies) > 1:
                    merged += 1
                top = int(vals[cnt.argmax()])
                if top < 0:
                    false_det += 1
                if top >= 0:
                    found.add(top)
                    c = fr.points[keep][gidx].mean(0)
                    bias.append(float(np.linalg.norm(c - seq.truth_pos[top, j])))
                    npts.append(len(gidx))
            det.append(len(found) / k)
    return {"frames": len(det), "detected": float(np.mean(det)), "merged_clusters": merged,
            "false_detections_per_frame": false_det / len(det),
            "points_per_detection_p50": float(np.median(npts)),
            "centroid_bias_p50_mm": float(np.median(bias)) * 1e3,
            "centroid_bias_p90_mm": float(np.quantile(bias, 0.9)) * 1e3}


def main() -> None:
    """python -m lrn.cloud [--save out/cloud.rrd] : frontend statistics, and a Rerun recording of
    one rendered scene (points coloured by their true source, truth boxes, detected clusters)."""
    import argparse

    from . import sim
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--save", help="write a Rerun recording of scene 0")
    a = ap.parse_args()
    ep = sim.simulate_groups(max(a.scenes, 1), 4, seed=2)
    print({k: round(v, 3) if isinstance(v, float) else v
           for k, v in frontend_stats(ep, 4, range(a.scenes)).items()})
    if not a.save:
        return
    from pathlib import Path

    import rerun as rr
    seq = render_scene(ep, 0, 4, frames=range(32, ep.pos.shape[1]), seed=0)
    rr.init("lerealitynet_cloud")
    Path(a.save).parent.mkdir(parents=True, exist_ok=True)
    rr.save(a.save)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    colors = {BELT: (95, 100, 120), END_FACE: (120, 125, 140), FLOOR: (70, 72, 80), RAIL: (150, 150, 160),
              BELT_SIDE: (110, 115, 130)}
    body = [(42, 120, 214), (235, 104, 52), (27, 175, 122), (237, 161, 0)]
    for j, fr in enumerate(seq.frames):
        rr.set_time("frame", sequence=32 + j)
        col = np.array([body[v] if v >= 0 else colors[int(v)] for v in fr.labels], np.uint8)
        rr.log("world/points", rr.Points3D(fr.points, colors=col, radii=0.002))
        rr.log("world/truth", rr.Boxes3D(centers=seq.truth_pos[:, j], half_sizes=seq.truth_half,
                                         colors=body))
        ds = detect(fr, seq.x_end, seq.z_floor, default_rig())
        if ds:
            rr.log("world/detected", rr.Boxes3D(centers=[d.centroid for d in ds],
                                                half_sizes=[d.extent for d in ds], colors=[(255, 255, 255)]))
    print(f"-> {a.save}  (open with: rerun {a.save})")


if __name__ == "__main__":
    main()
