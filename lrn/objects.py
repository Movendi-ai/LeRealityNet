"""Objects from points in world v1: position, uncertainty, extent, kind (box or sphere) and heading.

    python -m lrn.objects                               # world v1, the default two-camera rig
    python -m lrn.objects --rig-from PATH/TO/TAKE       # also the take's own camera rig (sim-to-real)

ObjectNet is PointObsNet (lrn/pointenc.py) with two more heads, for a world that rotates:
  kind     a logit, sphere vs box (the first "kind" attribute: it selects rolling or sliding
           dynamics in the process model, which is told each body's shape);
  heading  (cos 4 psi, sin 4 psi): a box looks the same every quarter turn, so its heading is
           known modulo 90 degrees; the extents are the box's own, in that heading's frame
           (x / y pairing: the better of the two).
Trained on rendered world-v1 scenes against the truth, scored on held-out scenes. With --rig-from,
half the training scenes are rendered by the real rig of a recorded take (its calibration:
positions, orientations, focal lengths, baselines), so the viewpoints match the real data, and the
take's object is then measured: its kind, extent and heading, frame by frame.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import sim
from .cloud import (
    CloudFrame,
    StereoCamera,
    cluster,
    default_rig,
    remove_support,
    render_frame,
    support_tolerance,
)
from .model import OUT, output_paths, soft_range
from .pointenc import LOG_SIG, P_SCALE, object_features
from .sim import S

SIZE = [S["hx"], S["hy"], S["hz"]]
CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "cloud"


class ObjectNet(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, width), nn.GELU(),
                                   nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, 12))

    def forward(self, pts: torch.Tensor, mask: torch.Tensor) -> dict:
        f = self.point(pts)
        f = torch.where(mask[..., None], f, torch.full_like(f, -1e4)).amax(1)
        n = mask.float().sum(1, keepdim=True)
        out = self.head(torch.cat([f, torch.log1p(n) / 5], 1))
        hd = out[:, 10:12]
        return {"dp": out[:, :3] * P_SCALE,
                "sigma": torch.exp(soft_range(out[:, 3:6], *LOG_SIG)),
                "extent": nn.functional.softplus(out[:, 6:9]) * P_SCALE,
                "sphere_logit": out[:, 9],
                "heading": hd / hd.norm(dim=1, keepdim=True).clamp(min=1e-6)}


def heading_deg(h: torch.Tensor) -> torch.Tensor:
    """(cos 4 psi, sin 4 psi) -> psi in degrees, in [-45, 45)."""
    return torch.rad2deg(torch.atan2(h[:, 1], h[:, 0]) / 4)


def rig_from_calibration(path: str | Path, width: int = 320) -> list[StereoCamera]:
    """The cameras of a recorded take (a movendi-cloudtake-1 directory), in the model frame (the
    take's belt frame turned 180 degrees about z, its belt centred on y = 0), rays subsampled to
    `width` per row. Camera roll is not modelled (the rays' "up" is the world's)."""
    from .take import MODEL_FROM_BELT, Take
    tk = Take(path)
    cams = tk.index.get("cameras") or json.loads((Path(path) / "calibration.json").read_text())["cameras"]
    out = []
    for c in cams.values():
        m = np.asarray(c["T_world_cam"], float)
        pos, fwd = tk.to_model(m[:3, 3][None])[0], MODEL_FROM_BELT @ m[:3, 2]
        k = c["intrinsics"]
        out.append(StereoCamera(position=tuple(pos), look_at=tuple(pos + fwd),
                                hfov_deg=float(np.degrees(2 * np.arctan(k["width"] / 2 / k["fx"]))),
                                width=width, height=int(width * k["height"] / k["width"]),
                                f_nominal=float(k["fx"]), baseline=float(k["baseline_m"])))
    return out


def corrupt(P: np.ndarray, C: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Segmentation noise of a real frontend, on one object's points: half the time a patch (up to
    2 cm) is lost, up to 5 % stray points appear inside its bounding box, and 30 % of the time a
    sliver of belt points under it is included."""
    if rng.random() < 0.5 and len(P) > 40:
        keep = np.linalg.norm(P - P[rng.integers(len(P))], axis=1) > rng.uniform(0.0, 0.02)
        if keep.sum() > 20:
            P, C = P[keep], C[keep]
    lo, hi = P.min(0) - 0.005, P.max(0) + 0.005
    n_s = rng.integers(0, max(1, int(0.05 * len(P))) + 1)
    extra = [rng.uniform(lo, hi, (n_s, 3))]
    if rng.random() < 0.3:
        n_b = rng.integers(1, max(2, int(0.1 * len(P))))
        b = rng.uniform(lo, hi, (n_b, 3))
        b[:, 2] = rng.uniform(0.0, 0.005, n_b)
        extra.append(b)
    E = np.concatenate(extra).astype(P.dtype)
    return np.concatenate([P, E]), np.concatenate([C, C[rng.integers(len(C), size=len(E))]])


def build(ep: sim.Episodes, k: int, scenes: range, frames: range, seed: int, rigs: list,
          augment: bool = False) -> dict:
    """Render scenes (scene g with rig g % len(rigs)), cut single-body clusters -> training arrays.
    augment: segmentation noise on each cluster (corrupt), for training."""
    rng = np.random.default_rng(seed)
    rows = {n: [] for n in ("feat", "centroid", "truth", "half", "sphere", "yaw", "rig")}
    for g in scenes:
        rig = rigs[g % len(rigs)]
        ids = list(range(g * k, g * k + k))
        sc = ep.scene[ids[0]]
        half = ep.scene[ids][:, SIZE]
        shape = ep.scene[ids][:, S["shape"]]
        x_end, z_floor = float(sc[S["x_end"]]), float(sc[S["z_floor"]])
        rails = (float(sc[S["rail_w"]]), float(sc[S["rail_h"]]))
        for f in frames:
            yaw = ep.yaw[ids, f] if ep.yaw is not None else np.zeros(k)
            pts, lab, cid = render_frame(rig, ep.pos[ids, f], half, x_end, z_floor, rng, yaw, shape, rails)
            tol = support_tolerance(CloudFrame(0.0, pts, lab, cid), rig)
            keep = remove_support(pts, x_end, z_floor, tol, rails)
            P, L, Cm = pts[keep], lab[keep], cid[keep]
            for gi in cluster(P):
                vals, cnt = np.unique(L[gi], return_counts=True)
                bodies = vals[(vals >= 0) & (cnt >= 0.2 * len(gi))]
                if len(bodies) != 1:
                    continue
                b = int(bodies[0])
                Pg, Cg = corrupt(P[gi], Cm[gi], rng) if augment else (P[gi], Cm[gi])
                feat, _, c, _ = object_features(Pg, Cg, rig, rng)
                rows["feat"].append(feat)
                rows["centroid"].append(c)
                rows["truth"].append(ep.pos[ids[b], f])
                rows["half"].append(half[b])
                rows["sphere"].append(shape[b])
                rows["yaw"].append(yaw[b])
                rows["rig"].append(g % len(rigs))
    return {n: torch.from_numpy(np.asarray(v, np.float32)) for n, v in rows.items()}


def losses(out: dict, d: dict, i) -> torch.Tensor:
    e = d["truth"][i] - (d["centroid"][i] + out["dp"])
    sig = out["sigma"]
    pos = (0.5 * (e / sig) ** 2 + torch.log(sig)).mean()
    h = d["half"][i]
    ex = out["extent"]
    swap = h[:, [1, 0, 2]]
    ext = torch.minimum((ex - h).abs().sum(1), (ex - swap).abs().sum(1)).mean() / 3 / P_SCALE
    sph = d["sphere"][i]
    kind = nn.functional.binary_cross_entropy_with_logits(out["sphere_logit"], sph)
    tgt = torch.stack([torch.cos(4 * d["yaw"][i]), torch.sin(4 * d["yaw"][i])], 1)
    head = (((out["heading"] - tgt) ** 2).sum(1) * (1 - sph)).sum() / (1 - sph).sum().clamp(min=1)
    return pos + ext + kind + head


def train(d: dict, steps: int = 4000, batch: int = 256, seed: int = 0) -> ObjectNet:
    torch.manual_seed(seed)
    net = ObjectNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    n = len(d["feat"])
    ones = torch.ones(batch, d["feat"].shape[1], dtype=torch.bool)
    for step in range(1, steps + 1):
        i = torch.randint(0, n, (batch,), generator=gen)
        loss = losses(net(d["feat"][i], ones), d, i)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step:5d} loss {loss.item():7.3f}", flush=True)
    return net.eval()


def score(net: ObjectNet, d: dict, sel: torch.Tensor | None = None) -> dict:
    sel = torch.ones(len(d["feat"]), dtype=torch.bool) if sel is None else sel
    dd = {k: v[sel] for k, v in d.items()}
    with torch.no_grad():
        out = net(dd["feat"], torch.ones(dd["feat"].shape[:2], dtype=torch.bool))
    est = dd["centroid"] + out["dp"]
    e_l = (est - dd["truth"]).norm(dim=1)
    e_c = (dd["centroid"] - dd["truth"]).norm(dim=1)
    h, ex = dd["half"], out["extent"]
    ext = torch.minimum((ex - h).abs().mean(1), (ex - h[:, [1, 0, 2]]).abs().mean(1))
    sph = dd["sphere"] > 0.5
    pred_sph = out["sphere_logit"] > 0
    box = ~sph
    dh = (heading_deg(out["heading"][box]) - torch.rad2deg(dd["yaw"][box])) % 90
    dh = torch.minimum(dh, 90 - dh)
    thin = box & ((h[:, 0] - h[:, 1]).abs() / h[:, :2].max(1).values > 0.2)     # clearly not square
    dth = (heading_deg(out["heading"][thin]) - torch.rad2deg(dd["yaw"][thin])) % 90
    dth = torch.minimum(dth, 90 - dth)
    return {"n": int(sel.sum()), "spheres": float(sph.float().mean()),
            "centroid_err_p50_mm": e_c.median().item() * 1e3, "learned_err_p50_mm": e_l.median().item() * 1e3,
            "learned_err_p90_mm": e_l.quantile(0.9).item() * 1e3,
            "learned_err_sphere_p50_mm": e_l[sph].median().item() * 1e3,
            "learned_err_box_p50_mm": e_l[box].median().item() * 1e3,
            "extent_err_mm": ext.mean().item() * 1e3,
            "kind_accuracy": (pred_sph == sph).float().mean().item(),
            "heading_err_p50_deg": dh.median().item(),
            "heading_err_p50_deg_not_square": dth.median().item() if len(dth) else float("nan")}


def measure_take(net: ObjectNet, take_path: str) -> dict:
    """The recorded take's labelled object, frame by frame: kind, extent, heading."""
    from .take import OBJECT_LABELS, Take
    tk = Take(take_path)
    rig = rig_from_calibration(take_path)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(len(tk)):
        fr = tk.frame(i)
        m = np.isin(fr.label, OBJECT_LABELS)
        if m.sum() < 200:
            continue
        P = tk.to_model(fr.xyz[m])
        C = fr.cam[m]
        groups = cluster(P, radius=0.02, min_points=30)
        if not groups:
            continue
        g = max(groups, key=len)
        feat, mask, c, _ = object_features(P[g], C[g], rig, rng)
        with torch.no_grad():
            out = net(torch.from_numpy(feat[None]), torch.from_numpy(mask[None]))
        rows.append({"frame": i, "p_sphere": torch.sigmoid(out["sphere_logit"])[0].item(),
                     "extent_mm": (out["extent"][0] * 1e3).tolist(),
                     "heading_deg": heading_deg(out["heading"])[0].item(),
                     "sigma_mm": (out["sigma"][0] * 1e3).tolist()})
    return {"frames": len(rows), "p_sphere_p50": float(np.median([r["p_sphere"] for r in rows])),
            "extent_p50_mm": np.median([r["extent_mm"] for r in rows], 0).tolist(), "rows": rows}


def results_md(rep: dict) -> str:
    rr = rep["result"]["all"]
    L = ["# Objects in world v1: position, extent, kind, heading", "",
         f"Generated by `python -m lrn.objects`: world-v1 scenes (half spheres, boxes at any heading), "
         f"train {rep['train_scenes']} scenes (sim groups seed 0), test {rep['test_scenes']} (seed 2), "
         f"single-body clusters; {rep['rigs']} camera rig(s).", "",
         "| objects | centroid error p50 | ObjectNet error p50 / p90 | spheres p50 | boxes p50 "
         "| extent error | kind accuracy | heading error p50 (all boxes / not square) |",
         "|---|---|---|---|---|---|---|---|",
         f"| {rr['n']} | {rr['centroid_err_p50_mm']:.1f} mm | {rr['learned_err_p50_mm']:.1f} / "
         f"{rr['learned_err_p90_mm']:.1f} mm | {rr['learned_err_sphere_p50_mm']:.1f} mm | "
         f"{rr['learned_err_box_p50_mm']:.1f} mm | {rr['extent_err_mm']:.1f} mm | "
         f"{rr['kind_accuracy']:.3f} | "
         f"{rr['heading_err_p50_deg']:.1f} / {rr['heading_err_p50_deg_not_square']:.1f} deg |"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scenes", type=int, default=150)
    ap.add_argument("--test-scenes", type=int, default=40)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--rig-from", help="a recorded take: also render with its camera rig, then measure it")
    ap.add_argument("--augment", action="store_true", help="segmentation noise on the training objects")
    ap.add_argument("--tag", default="", help="suffix of the checkpoint name")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rigs = [default_rig()] + ([rig_from_calibration(a.rig_from)] if a.rig_from else [])
    ep_tr = sim.simulate_groups(a.train_scenes, 4, seed=0, world="v1")
    ep_te = sim.simulate_groups(a.test_scenes, 4, seed=2, world="v1")
    frames = range(32, 180, 4)
    tr = build(ep_tr, 4, range(a.train_scenes), frames, 0, rigs, augment=a.augment)
    te = build(ep_te, 4, range(a.test_scenes), frames, 2, rigs)
    print(f"objects: train {len(tr['feat'])}, test {len(te['feat'])} ({time.time() - t0:.0f} s)", flush=True)
    net = train(tr, steps=a.steps)
    res = {"all": score(net, te)}
    for r in range(len(rigs)):
        res[f"rig{r}"] = score(net, te, te["rig"] == r)
    for k_, v in res.items():
        print(k_, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}, flush=True)
    real = None
    if a.rig_from:
        real = measure_take(net, a.rig_from)
        print(f"real take: {real['frames']} frames, P(sphere) p50 {real['p_sphere_p50']:.3f}, "
              f"extent p50 {np.round(real['extent_p50_mm'], 1)} mm", flush=True)
    stem = ("objectnet_realrig" if a.rig_from else "objectnet") + ("_aug" if a.augment else "") + a.tag
    ck = OUT / "models" / f"{stem}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "rigs": len(rigs)}, ck)
    js, md = output_paths(a.publish, "objects")
    rep = {"harness": "lrn.objects", "train_scenes": a.train_scenes, "test_scenes": a.test_scenes,
           "steps": a.steps, "rigs": len(rigs), "result": res,
           "real_take": None if real is None else {k_: v for k_, v in real.items() if k_ != "rows"}}
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(OUT.parent)}, {md.relative_to(OUT.parent)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
