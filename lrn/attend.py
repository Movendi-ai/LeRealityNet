"""Points attributed to tracks by attention, and tracks born from the points nobody claims.

    python -m lrn.attend                 # render, train, track: attention vs clusters vs oracle

Step 2 measured each object from a cluster cut by the classical frontend (voxel single linkage),
then associated clusters to tracks by NIS. Two bodies that touch make one cluster, and a cluster is
all-or-nothing for its track. Here the tracks decide which points are theirs:

  every foreground point i is scored against every live track j from its position relative to the
  track's PREDICTION (the process model's belief for this frame), the prediction's own sigma, the
  track's extent attribute and the direction to the camera that saw the point; a softmax over the
  tracks and one "nobody" slot gives the attribution. A track's points go to PointObsNet (step 2)
  for its measurement (position, sigma -> R, extent). The points nobody claims are clustered;
  a cluster far from every track is a birth (a tentative track, confirmed after 5 hits in 8
  frames, dropped after 3 straight misses while tentative).

AttendNet is trained on rendered frames against the true point labels, with track beliefs drawn
around the truth (log-uniform sigma 1 mm - 4 cm, 15 % of them off by 3 sigma, 30 % off by 2-15 cm
whatever their sigma (a body the model has lost: chosen on validation over 10 %), 20 % with an
unknown extent, missing tracks and ghost tracks), so it learns to use the prediction without trusting it
blindly. Every pipeline uses v2.1 as its process model, PointObsNet as its measurement model and
the same birth rule; the extent attribute replaces the true sizes the simulator would give.

Scored on multi-body scenes (4 bodies, sim groups seed 2), clean and with half the bodies pushed
once without warning:
  correct / swapped / missed   the 4 initial tracks, on frames where their body is visible
                               (at least 8 foreground points): the majority truth label of the
                               points the track measured from;
  contaminated                 its points held >= 20 % of another body's points;
  position error               the initial tracks' filtered position, visible frames;
  covered                      visible body-frames held by SOME confirmed track (a lost body
                               re-acquired by a birth counts: coverage, not identity);
  false tracks                 confirmed births per scene whose points were mostly support.
Pipelines: "attention"; "clusters" (step 2: clusters, greedy NIS association, with the 99 % gate
and with the gate tuned on validation);
"oracle" (the true labels decide: an upper bound for attribution).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import sim
from .cloud import CloudFrame, cluster, default_rig, remove_support, render_frame, support_tolerance
from .data import EpisodeSet
from .loop import GATE_99, Tracker
from .model import CHECKPOINTS, OUT, V21, load, output_paths
from .multi import associate
from .pointenc import P_SCALE, PointObsNet, object_features
from .predict import T
from .sim import S

K = 4                    # bodies per scene
BORN = 4                 # extra track slots per scene for births
MIN_PTS = 8              # points for a measurement (and for a body to count as visible)
BIRTH_MIN = 20           # points for a birth
DUP = 0.06               # m: no birth this close to a live track
DEFAULT_EXT = 0.025      # m: extent of a track that has not measured it yet
J_MAX = 6                # tracks per training frame
M_TRAIN = 384            # points per training frame
CKPT = Path(__file__).resolve().parent.parent / "checkpoints" / "cloud"
SIZE = [S["hx"], S["hy"], S["hz"]]
CLUSTER_GATE = 1e4       # the clusters pipeline's NIS gate, tuned on validation (sim seed 1; 11.3, 30,
                         # 100, 300, 1e3, 1e4): wider was better, clean and pushed; 1e4 is in effect
                         # nearest-neighbour association inside a scene


# --- data ----------------------------------------------------------------------------------------

def render_foreground(ep: sim.Episodes, groups: range, frames: range, seed: int) -> dict:
    """Render each scene-frame and keep the foreground (support removed): (points, camera, labels)."""
    digest = hashlib.sha1(ep.pos.tobytes()).hexdigest()[:10]
    key = f"{digest}_{groups.start}_{groups.stop}_{frames.start}_{frames.stop}_{frames.step}_{seed}"
    cache = OUT / "cache" / f"fg_{key}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    out = _render(ep, groups, frames, seed)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def _render(ep: sim.Episodes, groups: range, frames: range, seed: int) -> dict:
    rig = default_rig()
    rng = np.random.default_rng(seed)
    out = {}
    for g in groups:
        ids = list(range(g * K, g * K + K))
        sc = ep.scene[ids[0]]
        half = ep.scene[ids][:, SIZE]
        shape = ep.scene[ids][:, S["shape"]]
        rails = (float(sc[S["rail_w"]]), float(sc[S["rail_h"]]))
        x_end, z_floor = float(sc[S["x_end"]]), float(sc[S["z_floor"]])
        for f in frames:
            yaw = ep.yaw[ids, f] if ep.yaw is not None else None
            p, lab, cid = render_frame(rig, ep.pos[ids, f], half, x_end, z_floor, rng, yaw, shape, rails)
            tol = support_tolerance(CloudFrame(0.0, p, lab, cid), rig)
            keep = remove_support(p, x_end, z_floor, tol, rails)
            out[g, f] = (p[keep], cid[keep], lab[keep])
    return out


def cam_dirs(P: np.ndarray, C: np.ndarray, rig) -> np.ndarray:
    pos = np.stack([np.asarray(c.position, np.float32) for c in rig])[C.astype(int)]
    d = pos - P
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# --- the attention -------------------------------------------------------------------------------

class AttendNet(nn.Module):
    """Pairwise point-track scores plus a learned "nobody" score; softmax over tracks + nobody."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(15, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, 1))
        self.null = nn.Parameter(torch.zeros(()))

    def forward(self, pts, cdir, tp, tsig, text, tmask):
        """pts, cdir (B, M, 3); track prediction tp, its std tsig, extent text (B, J, 3); tmask (B, J).
        -> logits (B, M, J + 1), the last column is "nobody"."""
        rel = pts[:, :, None] - tp[:, None]                                  # (B, M, J, 3)
        ex = lambda t: t[:, None].expand_as(rel)                             # noqa: E731
        x = torch.cat([(rel / P_SCALE).clamp(-20, 20), (rel / ex(tsig)).clamp(-20, 20) / 5,
                       ex(torch.log(tsig / P_SCALE)), ex(text / P_SCALE),
                       cdir[:, :, None].expand_as(rel)], -1)
        lg = self.pair(x)[..., 0].masked_fill(~tmask[:, None], -1e4)
        return torch.cat([lg, self.null.expand(lg.shape[0], lg.shape[1], 1)], -1)


def training_batch(fg: dict, keys: list, ep: sim.Episodes, rng: np.random.Generator, b: int, rig,
                   far: float = 0.3):
    """Rendered frames + track beliefs drawn around the truth -> tensors and point targets."""
    pts = np.zeros((b, M_TRAIN, 3), np.float32)
    cd = np.zeros_like(pts)
    pm = np.zeros((b, M_TRAIN), bool)
    tp = np.zeros((b, J_MAX, 3), np.float32)
    ts = np.full((b, J_MAX, 3), 0.01, np.float32)
    te = np.full((b, J_MAX, 3), DEFAULT_EXT, np.float32)
    tm = np.zeros((b, J_MAX), bool)
    tgt = np.full((b, M_TRAIN), J_MAX, np.int64)
    for i in range(b):
        g, f = keys[rng.integers(len(keys))]
        P, C, L = fg[g, f]
        if len(P) == 0:
            continue
        idx = rng.choice(len(P), min(len(P), M_TRAIN), replace=False)
        m = len(idx)
        pts[i, :m], cd[i, :m], pm[i, :m] = P[idx], cam_dirs(P[idx], C[idx], rig), True
        slot = {}
        for body in rng.permutation(K):
            if rng.random() > 0.85:
                continue                                                     # a body without a track
            row = g * K + body
            sig = np.exp(rng.uniform(np.log(0.001), np.log(0.04))) * np.exp(rng.normal(0, 0.2, 3))
            err = rng.normal(0, 1, 3) * sig * (3.0 if rng.random() < 0.15 else 1.0)
            if rng.random() < far:                                           # a body the model lost
                u = rng.normal(0, 1, 3)
                err = u / np.linalg.norm(u) * rng.uniform(0.02, 0.15)
            j = len(slot)
            tp[i, j], ts[i, j], tm[i, j] = ep.pos[row, f] + err, sig, True
            te[i, j] = (ep.scene[row, SIZE] * rng.uniform(0.8, 1.25, 3) if rng.random() > 0.2
                        else DEFAULT_EXT)
            slot[body] = j
        if len(slot) < J_MAX and rng.random() < 0.3:                         # a ghost track
            j = len(slot)
            tp[i, j] = ep.pos[g * K + rng.integers(K), f] + rng.normal(0, 0.1, 3)
            ts[i, j] = np.exp(rng.uniform(np.log(0.001), np.log(0.04)))
            tm[i, j] = True
        lab = L[idx]
        tgt[i, :m] = [slot.get(int(v), J_MAX) for v in lab]
    t = lambda a: torch.from_numpy(a)                                        # noqa: E731
    return t(pts), t(cd), t(pm), t(tp), t(ts), t(te), t(tm), t(tgt)


def train(fg: dict, ep: sim.Episodes, steps: int = 4000, batch: int = 64, seed: int = 0,
          far: float = 0.3) -> AttendNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rig = default_rig()
    keys = [k_ for k_, v in fg.items() if len(v[0])]
    net = AttendNet()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(1, steps + 1):
        pts, cd, pm, tp, ts, te, tm, tgt = training_batch(fg, keys, ep, rng, batch, rig, far)
        lg = net(pts, cd, tp, ts, te, tm)
        loss = nn.functional.cross_entropy(lg[pm], tgt[pm])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            acc = (lg[pm].argmax(-1) == tgt[pm]).float().mean().item()
            print(f"step {step:5d} loss {loss.item():.4f} point accuracy {acc:.4f}", flush=True)
    return net.eval()


# --- tracking ------------------------------------------------------------------------------------

def measure(obs_net, sets: list, rig, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """sets: list of (points, cameras). -> position (n, 3), variance (n, 3), extent (n, 3),
    P(sphere) (n,) (ObjectNet; NaN for PointObsNet)."""
    if not sets:
        z = np.zeros((0, 3), np.float32)
        return z, z, z, np.zeros(0, np.float32)
    feats, cents = [], []
    for P, C in sets:
        feat, _, c, _ = object_features(P, C, rig, rng)
        feats.append(feat)
        cents.append(c)
    x = torch.from_numpy(np.stack(feats))
    with torch.no_grad():
        o = obs_net(x, torch.ones(x.shape[:2], dtype=torch.bool))
    if isinstance(o, dict):
        dp, sig, ext = o["dp"], o["sigma"], o["extent"]
        ps = torch.sigmoid(o["sphere_logit"]).numpy()
    else:
        (dp, sig, ext), ps = o, np.full(len(sets), np.nan, np.float32)
    return np.stack(cents) + dp.numpy(), sig.numpy() ** 2, ext.numpy(), ps


def majority(L: np.ndarray) -> tuple[int, bool]:
    """-> the majority truth label, and whether another body holds >= 20 % of the points."""
    vals, cnt = np.unique(L, return_counts=True)
    top = int(vals[cnt.argmax()])
    other = (vals >= 0) & (vals != top) & (cnt >= 0.2 * len(L))
    return top, bool(other.any())


def track_scenes(mode: str, ep: sim.Episodes, fg: dict, groups: int, pred, obs_net: PointObsNet,
                 att: AttendNet | None, q_scale: float = 2.0, seed: int = 0, gate: float = GATE_99) -> dict:
    """Run one pipeline over every scene. Returns per-slot records for scoring."""
    rig = default_rig()
    rng = np.random.default_rng(seed)
    es = EpisodeSet(ep, torch.device("cpu"), noise_seed=202)
    SL = K + BORN
    n = groups * SL
    frames = ep.pos.shape[1]
    body_row = np.array([g * K + (s if s < K else 0) for g in range(groups) for s in range(SL)])
    hist = es.obs[body_row, :T].clone()
    hist[np.arange(n) % SL >= K] = torch.tensor([50.0, 0.0, 0.0])            # unborn slots: far away
    scene = es.scene[body_row].clone()
    scene[:, SIZE] = DEFAULT_EXT                                              # sizes: measured, not given
    scene[:, S["shape"]] = 0.0                                                # kinds: measured too
    psph = np.full(n, 0.5, np.float32)                                        # P(sphere) per track
    trk = Tracker(pred, hist, scene, q_scale=q_scale)
    alive = np.arange(n) % SL < K
    confirmed = alive.copy()
    hits = np.zeros(n, int)
    age = np.zeros(n, int)
    misses = np.zeros(n, int)
    ext = np.full((n, 3), DEFAULT_EXT, np.float32)
    took = np.full((n, frames), -9, np.int16)            # -9 not alive, -8 no measurement, else label
    contam = np.zeros((n, frames), bool)
    conf_hist = np.zeros((n, frames), bool)
    means = np.zeros((n, frames, 3), np.float32)
    support_births = 0
    births = 0
    with torch.no_grad():
        for f in range(T, frames):
            trk.predict()
            p_hat = trk.p.numpy().copy()
            sig_hat = trk.P00.sqrt().numpy()
            z = np.zeros((n, 3), np.float32)
            R = np.ones((n, 3), np.float32)
            seen = np.zeros(n, bool)
            jobs, job_slot, job_lab, unclaimed = [], [], [], {}
            cand = {}                                                         # clusters mode
            for g in range(groups):
                P, C, L = fg[g, f]
                live = np.flatnonzero(alive[g * SL:(g + 1) * SL]) + g * SL
                if len(P) == 0:
                    unclaimed[g] = np.zeros(0, int)
                    continue
                if mode == "oracle":
                    owner = np.full(len(P), -1)
                    for s in live[live % SL < K]:
                        owner[L == s % SL] = s
                elif mode == "attention":
                    owner = np.full(len(P), -1)
                    if len(live):
                        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None]   # noqa: E731
                        lg = att(t(P), t(cam_dirs(P, C, rig)), t(p_hat[live]), t(sig_hat[live]),
                                 t(ext[live]), torch.ones(1, len(live), dtype=torch.bool))[0]
                        a = lg.argmax(-1).numpy()
                        owner = np.where(a < len(live), live[np.minimum(a, len(live) - 1)], -1)
                if mode in ("oracle", "attention"):
                    for s in live:
                        idx = np.flatnonzero(owner == s)
                        if len(idx) >= MIN_PTS:
                            jobs.append((P[idx], C[idx]))
                            job_slot.append(s)
                            job_lab.append(majority(L[idx]))
                    unclaimed[g] = np.flatnonzero(owner == -1)
                else:
                    cl = cluster(P)
                    cand[g] = (cl, len(jobs))
                    for gi in cl:
                        jobs.append((P[gi], C[gi]))
                        job_slot.append(-1)
                        job_lab.append(majority(L[gi]))
            zj, Rj, ej, pj = measure(obs_net, jobs, rig, rng)
            if mode == "clusters":
                for g, (cl, j0) in cand.items():
                    live = np.flatnonzero(alive[g * SL:(g + 1) * SL]) + g * SL
                    nc = len(cl)
                    used = np.zeros(nc, bool)
                    if len(live) and nc:
                        zz = zj[j0:j0 + nc]
                        rr = Rj[j0:j0 + nc]
                        d = ((zz[None] - p_hat[live][:, None]) ** 2
                             / (sig_hat[live][:, None] ** 2 + rr[None])).sum(-1)       # (tracks, clusters)
                        m = max(len(live), nc)
                        full = np.full((1, m, m), np.inf, np.float32)
                        full[0, :len(live), :nc] = np.where(d < gate, d, np.inf)
                        take = associate(torch.from_numpy(full))[0].numpy()[:len(live)]
                        for ti, cj in enumerate(take):
                            if cj >= 0:
                                job_slot[j0 + cj] = live[ti]
                                used[cj] = True
                    unclaimed[g] = (np.concatenate([cl[c] for c in range(nc) if not used[c]])
                                    if (~used).any() else np.zeros(0, int))
            for j, s in enumerate(job_slot):
                if s < 0:
                    continue
                z[s], R[s], seen[s] = zj[j], Rj[j], True
                ext[s] = 0.8 * ext[s] + 0.2 * ej[j] if hits[s] or s % SL < K else ej[j]
                if not np.isnan(pj[j]):
                    psph[s] = 0.8 * psph[s] + 0.2 * pj[j]
                took[s, f], contam[s, f] = job_lab[j]
            trk.correct(torch.from_numpy(z), torch.from_numpy(seen), torch.from_numpy(R))
            trk.scene[:, SIZE] = torch.from_numpy(ext)
            trk.scene[:, S["shape"]] = torch.from_numpy((psph > 0.5).astype(np.float32))
            # track management: tentative tracks confirm or die
            hits += seen & alive
            misses = np.where(seen, 0, misses + alive)
            age += alive
            dead = alive & ~confirmed & (misses >= 3)
            alive &= ~dead
            newly = alive & ~confirmed & (hits >= 5) & (age <= 8)
            confirmed |= newly
            dead = alive & ~confirmed & (age > 8)
            alive &= ~dead
            took[~alive, f] = -9
            took[alive & ~seen, f] = -8
            # births from unclaimed points
            p_now = trk.p.numpy()
            reset_rows, reset_p, reset_R, reset_e = [], [], [], []
            for g, idx in unclaimed.items():
                if len(idx) < BIRTH_MIN:
                    continue
                P, C, L = fg[g, f]
                Pu, Cu, Lu = P[idx], C[idx], L[idx]
                cl = [c for c in cluster(Pu) if len(c) >= BIRTH_MIN]
                if not cl:
                    continue
                zb, Rb, eb, pb = measure(obs_net, [(Pu[c], Cu[c]) for c in cl], rig, rng)
                for c, zc, rc, ec, pc in zip(cl, zb, Rb, eb, pb, strict=True):
                    slots = np.arange(g * SL, (g + 1) * SL)
                    if len(slots[alive[slots]]) and np.linalg.norm(p_now[slots[alive[slots]]] - zc,
                                                                   axis=1).min() < DUP:
                        continue
                    free = slots[(slots % SL >= K) & ~alive[slots]]
                    if not len(free):
                        break
                    s = free[0]
                    alive[s], confirmed[s], hits[s], age[s], misses[s] = True, False, 1, 1, 0
                    ext[s] = ec
                    psph[s] = 0.5 if np.isnan(pc) else pc
                    took[s, f], contam[s, f] = majority(Lu[c])
                    reset_rows.append(s)
                    reset_p.append(zc)
                    reset_R.append(rc)
                    reset_e.append(ec)
                    births += 1
            if reset_rows:
                rows = torch.tensor(reset_rows)
                trk.reset(rows, torch.from_numpy(np.stack(reset_p)), torch.from_numpy(np.stack(reset_R)))
                trk.scene[rows[:, None], torch.tensor(SIZE)] = torch.from_numpy(np.stack(reset_e))
                p_now = trk.p.numpy()
            conf_hist[:, f] = confirmed & alive
            means[:, f] = p_now
    # support births: confirmed born tracks whose measurements were mostly support
    for s in np.flatnonzero(np.arange(n) % SL >= K):
        lab = took[s][took[s] > -8]
        if conf_hist[s].any() and len(lab) and (lab < 0).mean() > 0.5:
            support_births += 1
    return {"took": took, "contam": contam, "confirmed": conf_hist, "means": means, "births": births,
            "support_tracks": support_births, "SL": SL, "groups": groups}


def score(rec: dict, ep: sim.Episodes, fg: dict) -> dict:
    SL, G = rec["SL"], rec["groups"]
    frames = ep.pos.shape[1]
    took, contam, conf = rec["took"], rec["contam"], rec["confirmed"]
    vis = np.zeros((G * K, frames), bool)
    for (g, f), (_, _, L) in fg.items():
        if g < G:
            for b in range(K):
                vis[g * K + b, f] = (L == b).sum() >= MIN_PTS
    vis[:, :T] = False
    init = np.array([g * SL + b for g in range(G) for b in range(K)])
    own = np.tile(np.arange(K), G)
    t_ = took[init]
    correct = (t_ == own[:, None]) & vis
    swapped = (t_ > -8) & (t_ != own[:, None]) & vis                     # another body, or support
    missed = (t_ <= -8) & vis
    err = np.linalg.norm(rec["means"][init] - ep.pos[:G * K], axis=-1)[vis]
    covered = np.zeros_like(vis)
    for g in range(G):
        for s in range(SL):
            tk = took[g * SL + s]
            for b in range(K):
                covered[g * K + b] |= (tk == b) & conf[g * SL + s]
    kf = ep.kick_frame[:G * K]
    after = vis & (np.arange(frames)[None] >= np.where(kf >= 0, kf, frames)[:, None])
    nv, na = vis.sum(), after.sum()
    out = {"body_frames": int(nv), "correct": correct.sum() / nv, "swapped": swapped.sum() / nv,
           "missed": missed.sum() / nv, "contaminated": (contam[init] & vis).sum() / nv,
           "err_p50_mm": float(np.median(err)) * 1e3, "err_p90_mm": float(np.quantile(err, 0.9)) * 1e3,
           "covered": (covered & vis).sum() / nv, "births_per_scene": rec["births"] / G,
           "false_tracks_per_scene": rec["support_tracks"] / G}
    if na:
        out |= {"pushed_body_frames": int(na), "correct_after_push": (correct & after).sum() / na,
                "covered_after_push": (covered & after).sum() / na}
    return {k_: float(v) if isinstance(v, np.floating) else v for k_, v in out.items()}


def load_obs_net() -> PointObsNet:
    net = PointObsNet()
    path = CKPT / "pointobs.pt"
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return net.eval()


def results_md(rep: dict, source: str | None = None) -> str:
    """The table, from the json alone. `source`: where the json was written (default: the published
    results/attend*.json)."""
    world = rep.get("world", "v0")
    source = source or f"results/attend{'' if world == 'v0' else f'_{world}'}.json"
    L = [f"# Attention attribution vs clusters (point clouds, several bodies, world {world})", "",
         f"Generated by `python -m lrn.attend` ({rep['date']}); every number is from "
         f"`{source}`. {rep['test_scenes']} scenes x {K} bodies (sim groups seed 2, world "
         f"{world}), rendered by the two-camera stereo rig, frames 32-179. Process model "
         f"`{Path(rep['process']).name}`, measurement model {rep['measure']} (sizes and kinds measured, "
         "not given), the same births for every pipeline. Pushed: half the bodies pushed once, "
         "unannounced.", "",
         "| scenes | pipeline | correct | swapped | missed | contaminated | position error p50 / p90 (mm) "
         "| covered | correct after push | covered after push | births / scene | false tracks / scene |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        ap_ = (f"{r['correct_after_push']:.3f} | {r['covered_after_push']:.3f}" if "correct_after_push" in r
               else "- | -")
        L.append(f"| {r['scenes']} | {r['pipeline']} | {r['correct']:.3f} | {r['swapped']:.3f} | "
                 f"{r['missed']:.3f} | {r['contaminated']:.3f} | "
                 f"{r['err_p50_mm']:.1f} / {r['err_p90_mm']:.1f} | {r['covered']:.3f} | {ap_} | "
                 f"{r['births_per_scene']:.2f} | "
                 f"{r['false_tracks_per_scene']:.2f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scenes", type=int, default=150)
    ap.add_argument("--test-scenes", type=int, default=50)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--world", default="v0", choices=sim.WORLDS)
    ap.add_argument("--process", help="process-model checkpoint (default: v2.1 in world v0, v3 in v1)")
    ap.add_argument("--measure", choices=("pointobs", "objectnet"), default=None,
                    help="measurement model (default: pointobs in world v0, objectnet in v1)")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(True)
    t0 = time.time()
    ep_tr = sim.simulate_groups(a.train_scenes, K, seed=0, kick_frac=0.5, world=a.world)
    fg_tr = render_foreground(ep_tr, range(a.train_scenes), range(32, 180, 4), seed=0)
    print(f"train frames rendered ({time.time() - t0:.0f} s)", flush=True)
    att = train(fg_tr, ep_tr, steps=a.steps)
    sfx = "" if a.world == "v0" else f"_{a.world}"
    ck = OUT / "models" / f"attend{sfx}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": att.state_dict()}, ck)
    torch.set_grad_enabled(False)
    if (a.measure or ("pointobs" if a.world == "v0" else "objectnet")) == "objectnet":
        from .objects import ObjectNet
        obs_net = ObjectNet()
        state = torch.load(CKPT / "objectnet.pt", map_location="cpu", weights_only=True)["state"]
        obs_net.load_state_dict(state)
        obs_net.eval()
    else:
        obs_net = load_obs_net()
    a.process = a.process or (V21 if a.world == "v0" else CHECKPOINTS / "v3_s0.pt")
    pred = load(a.process, torch.device("cpu"))
    rows = []
    for cond, kick in (("clean", 0.0), ("pushed", 0.5)):
        ep = sim.simulate_groups(a.test_scenes, K, seed=2, kick_frac=kick, world=a.world)
        fg = render_foreground(ep, range(a.test_scenes), range(T, ep.pos.shape[1]), seed=2)
        print(f"{cond}: test frames rendered ({time.time() - t0:.0f} s)", flush=True)
        for mode, gate in (("clusters", GATE_99), ("clusters", CLUSTER_GATE), ("attention", None),
                           ("oracle", None)):
            name = mode if gate is None else f"{mode}, NIS gate {gate:g}"
            rec = track_scenes(mode, ep, fg, a.test_scenes, pred, obs_net, att, gate=gate or GATE_99)
            r = score(rec, ep, fg)
            rows.append({"scenes": cond, "pipeline": name, **r})
            print(f"{cond:>6s} {name:>24s} " + " ".join(f"{k_} {v:.3f}" if isinstance(v, float) else
                                                       f"{k_} {v}" for k_, v in r.items()), flush=True)
    rep = {"harness": "lrn.attend", "date": _dt.datetime.now().isoformat(timespec="minutes"),
           "train_scenes": a.train_scenes, "test_scenes": a.test_scenes, "steps": a.steps, "rows": rows}
    proc = Path(a.process).resolve()                 # recorded relative to the repository, no local path
    proc = proc.relative_to(OUT.parent) if proc.is_relative_to(OUT.parent) else Path(proc.name)
    rep.update(world=a.world, process=str(proc), measure=type(obs_net).__name__)
    js, md = output_paths(a.publish, f"attend{sfx}")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep, source=str(js.relative_to(OUT.parent))))
    print(f"-> {js.relative_to(OUT.parent)}, {md.relative_to(OUT.parent)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
