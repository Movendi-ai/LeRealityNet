"""A learned measurement model: from an object's points to its position, uncertainty and extent.

    python -m lrn.pointenc              # build data, train, score against the classical frontend

The classical frontend (lrn/cloud.py) turns a cluster of points into its centroid. For a partial
stereo view that centroid is pulled toward the visible faces (17 mm median bias on 2-8 cm boxes).
PointObsNet reads the cluster itself, each point as (position relative to the cluster centroid, unit
direction to the camera that saw it), through a shared per-point MLP and a max-pool (PointNet),
and returns:
  dp       a correction of the centroid toward the object's true centre,
  sigma    a per-axis std of that estimate (the Kalman filter's measurement noise R = sigma^2),
  extent   the object's half-extents (its first attribute).
Trained on rendered scenes against the exact truth (Gaussian NLL for the position, L1 for the
extent); scored on held-out scenes. This is the "measurement model learned rather than supplied"
of the reality-model draft, in its smallest form.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from . import sim
from .cloud import CloudFrame, cluster, default_rig, remove_support, render_frame, support_tolerance
from .model import OUT, output_paths, soft_range
from .sim import S

N_PTS = 128                          # points per object (subsampled or padded)
P_SCALE = 0.05                       # m, scale of positions and offsets
LOG_SIG = (np.log(0.001), np.log(0.1))   # measurement std 1 mm .. 10 cm


class PointObsNet(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, width), nn.GELU(),
                                   nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, 9))

    def forward(self, pts: torch.Tensor, mask: torch.Tensor):
        """pts (B, N, 6): position relative to the centroid / P_SCALE and camera direction; mask (B, N).
        -> dp (B, 3) m, sigma (B, 3) m, extent (B, 3) m."""
        f = self.point(pts)
        f = torch.where(mask[..., None], f, torch.full_like(f, -1e4)).amax(1)
        n = mask.float().sum(1, keepdim=True)
        out = self.head(torch.cat([f, torch.log1p(n) / 5], 1))
        dp = out[:, :3] * P_SCALE
        sigma = torch.exp(soft_range(out[:, 3:6], *LOG_SIG))
        extent = nn.functional.softplus(out[:, 6:9]) * P_SCALE
        return dp, sigma, extent


def object_features(points: np.ndarray, cams: np.ndarray, rig, rng: np.random.Generator):
    """One cluster -> (N_PTS, 6) features, mask, centroid, aabb half-extents."""
    c = points.mean(0)
    ext = (points.max(0) - points.min(0)) / 2
    idx = rng.choice(len(points), N_PTS, replace=len(points) < N_PTS)
    p = points[idx]
    cam_pos = np.stack([np.asarray(rig[int(i)].position) for i in cams[idx]])
    d = cam_pos - p
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    feat = np.concatenate([(p - c) / P_SCALE, d], 1).astype(np.float32)
    mask = np.ones(N_PTS, bool)                 # all valid (duplicates are harmless for max-pooling)
    return feat, mask, c, ext


def build(ep: sim.Episodes, k: int, scenes: range, frames: range, seed: int) -> dict:
    """Render scenes, detect clusters, keep single-body clusters -> arrays for training/scoring."""
    rig = default_rig()
    rng = np.random.default_rng(seed)
    F, M, C, E, T, H, G = [], [], [], [], [], [], []
    for g in scenes:
        ids = list(range(g * k, g * k + k))
        sc = ep.scene[ids[0]]
        half = ep.scene[ids][:, [S["hx"], S["hy"], S["hz"]]]
        x_end, z_floor = float(sc[S["x_end"]]), float(sc[S["z_floor"]])
        for f in frames:
            pts, lab, cid = render_frame(rig, ep.pos[ids, f], half, x_end, z_floor, rng)
            fr = CloudFrame(0.0, pts, lab, cid)
            keep = remove_support(pts, x_end, z_floor, support_tolerance(fr, rig))
            P, L, Cm = pts[keep], lab[keep], cid[keep]
            for gi in cluster(P):
                vals, cnt = np.unique(L[gi], return_counts=True)
                bodies = vals[(vals >= 0) & (cnt >= 0.2 * len(gi))]
                if len(bodies) != 1:                      # merged clusters and support clutter out
                    continue
                b = int(bodies[0])
                feat, mask, c, ext = object_features(P[gi], Cm[gi], rig, rng)
                F.append(feat)
                M.append(mask)
                C.append(c)
                E.append(ext)
                T.append(ep.pos[ids[b], f])
                H.append(half[b])
                G.append((g, b, f))
    return {k_: torch.from_numpy(np.asarray(v, np.float32)) for k_, v in
            (("feat", F), ("centroid", C), ("aabb", E), ("truth", T), ("half", H))} | {
        "mask": torch.from_numpy(np.asarray(M)), "key": np.asarray(G)}


def train(data: dict, steps: int = 3000, batch: int = 256, seed: int = 0) -> PointObsNet:
    torch.manual_seed(seed)
    net = PointObsNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(data["feat"])
    gen = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        i = torch.randint(0, n, (batch,), generator=gen)
        dp, sig, ext = net(data["feat"][i], data["mask"][i])
        e = data["truth"][i] - (data["centroid"][i] + dp)
        loss = ((0.5 * (e / sig) ** 2 + torch.log(sig)).mean()
                + (ext - data["half"][i]).abs().mean() / P_SCALE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step:5d} loss {loss.item():7.3f}", flush=True)
    return net.eval()


def score(net: PointObsNet, data: dict) -> dict:
    with torch.no_grad():
        dp, sig, ext = net(data["feat"], data["mask"])
    est = data["centroid"] + dp
    e_learn = (est - data["truth"]).norm(dim=1)
    e_class = (data["centroid"] - data["truth"]).norm(dim=1)
    z = ((est - data["truth"]) / sig).abs()
    return {"n": len(e_learn),
            "centroid_err_p50_mm": e_class.median().item() * 1e3,
            "centroid_err_p90_mm": e_class.quantile(0.9).item() * 1e3,
            "learned_err_p50_mm": e_learn.median().item() * 1e3,
            "learned_err_p90_mm": e_learn.quantile(0.9).item() * 1e3,
            "aabb_extent_err_mm": (data["aabb"] - data["half"]).abs().mean().item() * 1e3,
            "learned_extent_err_mm": (ext - data["half"]).abs().mean().item() * 1e3,
            "sigma_p50_mm": sig.median().item() * 1e3,
            "coverage_1sigma": (z <= 1).float().mean().item(),
            "coverage_2sigma": (z <= 2).float().mean().item()}


def measure_sequence(net: PointObsNet, pos: np.ndarray, half: np.ndarray, x_end: float, z_floor: float,
                     rng: np.random.Generator) -> dict:
    """Render one body's trajectory frame by frame -> per-frame classical and learned measurements.
    A frame with no single-body cluster is unobserved."""
    rig = default_rig()
    F = len(pos)
    seen = np.zeros(F, bool)
    cen = np.zeros((F, 3), np.float32)
    est = np.zeros((F, 3), np.float32)
    var = np.zeros((F, 3), np.float32)
    ext = np.zeros((F, 3), np.float32)
    for f in range(F):
        pts, lab, cid = render_frame(rig, pos[f:f + 1], half[None], x_end, z_floor, rng)
        fr = CloudFrame(0.0, pts, lab, cid)
        keep = remove_support(pts, x_end, z_floor, support_tolerance(fr, rig))
        P, Cm = pts[keep], cid[keep]
        groups = cluster(P)
        if not groups:
            continue
        g = max(groups, key=len)
        feat, mask, c, _ = object_features(P[g], Cm[g], rig, rng)
        with torch.no_grad():
            dp, sig, ex = net(torch.from_numpy(feat[None]), torch.from_numpy(mask[None]))
        seen[f] = True
        cen[f] = c
        est[f] = c + dp[0].numpy()
        var[f] = sig[0].numpy() ** 2
        ext[f] = ex[0].numpy()
    return {"seen": seen, "centroid": cen, "learned": est, "var": var, "extent": ext}


def loop_eval(net: PointObsNet, class_sigma: np.ndarray, n: int = 60, seed: int = 2) -> dict:
    """Track single bodies from rendered point clouds: classical centroid (R = its measured error
    variance) vs learned measurement (R = its own sigma^2), with constant velocity and v2.1."""
    from .hypotheses import forecast_from, snapshot
    from .loop import Tracker
    from .model import V21, load
    from .predict import ConstantVelocity, T
    ep = sim.simulate(n, seed=seed)
    rng = np.random.default_rng(seed + 50)
    seqs = []
    for i in range(n):
        sc = ep.scene[i]
        seqs.append(measure_sequence(net, ep.pos[i], sc[[S["hx"], S["hy"], S["hz"]]],
                                     float(sc[S["x_end"]]), float(sc[S["z_floor"]]), rng))
    truth = torch.from_numpy(ep.pos)
    scene = torch.from_numpy(ep.scene)
    seen = torch.from_numpy(np.stack([s["seen"] for s in seqs]))
    models = {"cv": (ConstantVelocity(), {"q_scale": 1.0, "sigma_a": 10.0}),
              "v2.1": (load(V21, torch.device("cpu")), {"q_scale": 2.0, "sigma_a": 1.0})}
    out = {"n": n, "observed_frac": seen[:, T:].float().mean().item()}
    for src in ("centroid", "learned"):
        z = torch.from_numpy(np.stack([s[src] for s in seqs]))
        R = (torch.from_numpy(np.stack([s["var"] for s in seqs])) if src == "learned"
             else torch.from_numpy(np.broadcast_to(class_sigma ** 2, z.shape).copy()).float())
        # frames before the first detection: hold the first detection (the history needs 32 frames)
        for i in range(n):
            idx = np.flatnonzero(seqs[i]["seen"])
            if len(idx):
                first = idx[0]
                z[i, :first] = z[i, first]
                for f in range(1, z.shape[1]):              # hold through unobserved frames
                    if not seqs[i]["seen"][f]:
                        z[i, f] = z[i, f - 1]
        for mname, (pred, kw) in models.items():
            trk = Tracker(pred, z[:, :T], scene, **kw)
            post_err, snap = [], None
            fc_at = torch.full((n,), 100)
            with torch.no_grad():
                for f in range(T, z.shape[1]):
                    trk.predict()
                    trk.correct(z[:, f], seen[:, f], R[:, f])
                    post_err.append((trk.p - truth[:, f]).norm(dim=-1)[seen[:, f]])
                    snap = snapshot(trk, fc_at == f, snap)
                fc = forecast_from(trk, snap, 30)[:, 0]
            e_fc = (fc - truth[:, 130]).norm(dim=-1)
            pe = torch.cat(post_err)
            out[f"{src}|{mname}"] = {"filtered_err_p50_mm": pe.median().item() * 1e3,
                                     "filtered_err_p90_mm": pe.quantile(0.9).item() * 1e3,
                                     "forecast_0p5s_p50_mm": e_fc.median().item() * 1e3}
            print(src, mname, {k: round(v, 1) for k, v in out[f"{src}|{mname}"].items()}, flush=True)
    return out


def results_md(rep: dict) -> str:
    res, loop = rep["result"], rep["loop"]
    L = ["# Learned measurement model (point encoder) vs classical centroid", "",
         f"Generated by `python -m lrn.pointenc`: rendered stereo scenes (train {rep['train_scenes']} "
         f"scenes, sim groups seed 0; test {rep['test_scenes']} scenes, seed 2), single-body clusters from "
         "the classical frontend.", "",
         "| measurement | position error p50 / p90 (mm) | extent error (mm, mean abs) |", "|---|---|---|",
         f"| classical centroid + AABB | {res['centroid_err_p50_mm']:.1f} / "
         f"{res['centroid_err_p90_mm']:.1f} | "
         f"{res['aabb_extent_err_mm']:.1f} |",
         f"| PointObsNet | {res['learned_err_p50_mm']:.1f} / {res['learned_err_p90_mm']:.1f} | "
         f"{res['learned_extent_err_mm']:.1f} |", "",
         f"PointObsNet's sigma: median {res['sigma_p50_mm']:.1f} mm; per-axis coverage of 1 / 2 sigma "
         f"{res['coverage_1sigma']:.2f} / {res['coverage_2sigma']:.2f} (Gaussian 0.683 / 0.954)."]
    if loop:
        L += ["", f"## Tracking from point clouds ({loop['n']} single-body test trajectories, sim seed 2; "
              f"{loop['observed_frac'] * 100:.0f} % of frames observed)", "",
              "| measurement | process model | filtered error p50 / p90 (mm) | 0.5 s forecast p50 (mm) |",
              "|---|---|---|---|"]
        for src in ("centroid", "learned"):
            for m in ("cv", "v2.1"):
                r = loop[f"{src}|{m}"]
                L.append(f"| {src} | {m} | {r['filtered_err_p50_mm']:.1f} / {r['filtered_err_p90_mm']:.1f} | "
                         f"{r['forecast_0p5s_p50_mm']:.1f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scenes", type=int, default=150)
    ap.add_argument("--test-scenes", type=int, default=40)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--loop-n", type=int, default=60, help="single-body trajectories tracked (0: skip)")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ep_tr = sim.simulate_groups(a.train_scenes, 4, seed=0)
    ep_te = sim.simulate_groups(a.test_scenes, 4, seed=2)
    frames = range(32, 180, 4)
    tr = build(ep_tr, 4, range(a.train_scenes), frames, seed=0)
    te = build(ep_te, 4, range(a.test_scenes), frames, seed=2)
    print(f"objects: train {len(tr['feat'])}, test {len(te['feat'])} ({time.time() - t0:.0f} s)", flush=True)
    net = train(tr, steps=a.steps)
    res = score(net, te)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()})
    class_sigma = (tr["centroid"] - tr["truth"]).std(0).numpy()      # the classical centroid's error
    loop = loop_eval(net, class_sigma, n=a.loop_n) if a.loop_n > 0 else None
    ck = OUT / "models" / "pointobs.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict()}, ck)
    js, md = output_paths(a.publish, "pointenc")
    rep = {"harness": "lrn.pointenc", "train_scenes": a.train_scenes, "test_scenes": a.test_scenes,
           "steps": a.steps, "result": res, "loop": loop}
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(OUT.parent)}, {md.relative_to(OUT.parent)}")


if __name__ == "__main__":
    main()
