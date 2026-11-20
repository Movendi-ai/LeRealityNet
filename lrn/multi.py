"""Several bodies, unlabeled observations: identity is something the model has to keep.

Each scene has k bodies sharing one world. Every frame the sensor returns the positions of the
bodies it can see, WITHOUT saying which is which; each body is hidden for random gaps. The model
keeps one track per body (its own belief of where that body is, with a covariance), predicts all
of them, associates the observations to the tracks by likelihood (greedy on NIS inside the 99 %
gate), corrects the tracks that got an observation and lets the others coast on prediction.

The impulse hypothesis (on by default, `impulse=IMPULSE`): a track that had its body last frame
and finds nothing now, while an observation is left unclaimed, may have been pushed; it may take that
observation inside the 99 % gate of a prediction widened by an unknown velocity change of about
1 m/s. It brings H2's pushed scenes from about 70 % to about 90 % correct (pre-registered,
docs/design.md).

The elimination rule (on by default, `eliminate=ELIMINATE`): an observation nobody claims (a stray)
belongs to a track that holds nothing; a track that holds its body after the stray appeared is not
its owner. When one candidate is left, it takes the stray; a closed set (as many strays as
candidates) is paired by distance to the predictions. It finds bodies pushed while hidden: H2's
pushed scenes go from about 90 % to about 95 % correct (pre-registered, docs/design.md). The
published tables keep the association without the two rules, and with the impulse hypothesis only,
as ablations.

`recover=True` also hands observations nobody took to tracks that took nothing, without a gate. It
is off by default because it was measured to hurt every process model (baseline swaps 6 % -> 24 %,
300 scenes, historical run of 23 Sep 2026): a track that took nothing is usually a track whose body is
hidden, and giving it a stray observation creates the identity swap it was meant to prevent.

A wrong association corrupts that track's history and state, so errors compound, as they do in a
real system. The process model is the only thing that differs between rows.

    python -m lrn.multi            # -> out/results/ (run lrn.loop first: it tunes the noise scales)
    python -m lrn.multi --publish  # -> results/multi.json, docs/results_multi.md

Metrics, over every track-frame where the track's own body is visible:
- correct: the track took its own body's observation;
- swapped: it took another body's observation (an identity error);
- missed: it took nothing (its body was outside its gate: the track is lost);
- after a gap: the same, on the first frame the body is visible again;
- owned at the end: the fraction of tracks that took their own body's observation on that body's
  last visible frame.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import itertools
import json

import numpy as np
import torch

from . import sim
from .data import EpisodeSet
from .loop import GATE_99, Tracker
from .model import OUT, load, model_paths, output_paths
from .predict import SIGMA_OBS, Ballistic, ConstantVelocity, QuadraticFit, T
from .sim import DT

K_BODIES = 4
STRAY_LINK = 0.05        # m, a stray observation is the same stream if it moved less from its guess
IMPULSE = 1.0            # m/s, the impulse hypothesis (docs/design.md; 0 turns it off)
ELIMINATE = True         # the elimination rule (docs/design.md)
GAP_RATE = 1 / 45        # per body per frame, chance a gap starts
GAP_LEN = (6, 45)        # frames (0.1-0.75 s)
ROOT = OUT.parent


def visibility(n: int, frames: int, seed: int) -> torch.Tensor:
    """(n, frames) bool: the first T frames visible (a full history to start from), then random gaps."""
    rng = np.random.default_rng(seed)
    vis = np.ones((n, frames), bool)
    for f in range(T, frames):
        start = rng.random(n) < GAP_RATE
        for i in np.flatnonzero(start):
            vis[i, f:f + rng.integers(GAP_LEN[0], GAP_LEN[1] + 1)] = False
    return torch.from_numpy(vis)


def taken(take: torch.Tensor, k: int) -> torch.Tensor:
    """(G, k) bool: the observations some track took. take (G, k tracks), -1 for none."""
    return (take[:, :, None] == torch.arange(k)).any(1)


def associate(nis: torch.Tensor) -> torch.Tensor:
    """Greedy assignment per group. nis (G, k tracks, k observations), inf = not allowed.
    -> (G, k) index of the observation each track takes, -1 for none."""
    g, k, _ = nis.shape
    nis = nis.clone()
    take = torch.full((g, k), -1, dtype=torch.long)
    rows = torch.arange(g)
    for _ in range(k):
        flat = nis.reshape(g, -1)
        best, idx = flat.min(1)
        ok = torch.isfinite(best)
        ti, oj = idx // k, idx % k
        take[rows[ok], ti[ok]] = oj[ok]
        nis[rows[ok], ti[ok], :] = float("inf")
        nis[rows[ok], :, oj[ok]] = float("inf")
    return take


def track(pred, es: EpisodeSet, vis: torch.Tensor, k: int, q_scale: float, sigma_a: float,
          recover: bool = False, states: bool = False, attribution: str = "predicted",
          actions: bool = False, impulse: float = 0.0, eliminate: bool = False) -> dict:
    """impulse > 0: the impulse hypothesis (m/s, see below), how a pushed body is found again.
    eliminate=True: the elimination rule (see below), how a body lost while hidden is found again.
    Both are on in the harnesses (IMPULSE, ELIMINATE) and off here by default.
    states=True also returns the per-frame track means and variances (for the viewer).
    actions=True announces each push to models that take actions (a commanded intervention).
    attribution="static" associates with each track's last corrected position instead of its
    prediction (the filter still predicts and corrects): the H2 ablation of the reality-model draft."""
    n, frames = es.n, es.frames
    g = n // k
    allt = torch.arange(n)
    ah = es.action_at(allt[:, None], torch.arange(T)[None].expand(n, -1)) if actions else None
    trk = Tracker(pred, es.obs[:, :T], es.scene, q_scale, sigma_a, act_hist=ah)
    own = torch.arange(n) % k                                   # body index of each track inside its group
    took = torch.full((n, frames), -2, dtype=torch.long)       # -2 before start, -1 none, else body index
    means = torch.zeros(n, frames, 3)
    pvars = torch.zeros(n, frames, 3)
    pushed = torch.zeros(n, frames, dtype=torch.bool)          # re-acquired under the impulse hypothesis
    found = torch.zeros(n, frames, dtype=torch.bool)           # re-acquired by elimination
    strays: list[list[dict]] = [[] for _ in range(g)]          # per group: unclaimed observation streams
    with torch.no_grad():
        last = trk.p.clone()                                    # last corrected position per track
        for f in range(T, frames):
            trk.predict(es.action_at(allt, torch.full_like(allt, f)) if actions else None)
            z = es.obs[:, f].reshape(g, k, 3)                   # observations of the group's bodies
            v = vis[:, f].reshape(g, k)
            p = (trk.p if attribution == "predicted" else last).reshape(g, k, 3)
            var = (trk.P00 + SIGMA_OBS ** 2).reshape(g, k, 3)
            raw = ((z[:, None] - p[:, :, None]) ** 2 / var[:, :, None]).sum(-1)   # (g, track, obs)
            inf = torch.full_like(raw, float("inf"))
            take = associate(torch.where(v[:, None, :] & (raw < GATE_99), raw, inf))   # (g, k)
            if recover:
                # the number of bodies is known: leftover observations go to leftover tracks by
                # likelihood, without a gate (how a lost track is found again)
                used = taken(take, k)
                free_t = (take < 0)[:, :, None]
                free_o = (v & ~used)[:, None, :]
                late = associate(torch.where(free_t & free_o, raw, inf))
                take = torch.where(take >= 0, take, late)
            if impulse > 0:
                # the impulse hypothesis: a track that had its body last frame and finds nothing now,
                # while an observation is left unclaimed, may have been pushed. A push changes the
                # velocity by an unknown dv ~ N(0, impulse^2) per axis at this frame; the prediction
                # gains that uncertainty (P00 + s^2 dt^2, P01 + s^2 dt, P11 + s^2) and the track may
                # take a leftover observation inside the 99 % gate of the widened prediction. A hidden
                # body leaves no observation behind, so this does not hand strays to hidden tracks.
                # (Widening tracks hidden for m frames by s^2 (m dt)^2 as well fails: 7-17 % swaps;
                # docs/design.md, the impulse hypothesis.)
                s2 = impulse ** 2
                used = taken(take, k)
                fresh = (took[:, f - 1] != -1).reshape(g, k)            # had its body last frame
                cand = ((take < 0) & fresh)[:, :, None] & (v & ~used)[:, None, :]
                var_i = var + s2 * DT * DT
                raw_i = ((z[:, None] - p[:, :, None]) ** 2 / var_i[:, :, None]).sum(-1)
                late = associate(torch.where(cand & (raw_i < GATE_99), raw_i, inf))
                hit = (late >= 0).reshape(n)
                if hit.any():
                    trk.P00 = torch.where(hit[:, None], trk.P00 + s2 * DT * DT, trk.P00)
                    trk.P01 = torch.where(hit[:, None], trk.P01 + s2 * DT, trk.P01)
                    trk.P11 = torch.where(hit[:, None], trk.P11 + s2, trk.P11)
                    take = torch.where(take >= 0, take, late)
                    pushed[:, f] = hit
            reborn = torch.zeros(g, k, dtype=torch.bool)
            if eliminate:
                # the elimination rule: an observation nobody claims belongs to a track that holds
                # nothing. A track that holds its body at any frame after the stray first appeared is
                # not its owner. Strays are followed frame to frame by proximity; when exactly one
                # candidate is left, it takes the stray (its state restarts there).
                left = v & ~taken(take, k)
                free = take < 0
                busy = left.any(1) | torch.tensor([bool(x) for x in strays])
                for gi in torch.nonzero(busy).flatten().tolist():
                    obs = {j: z[gi, j] for j in torch.nonzero(left[gi]).flatten().tolist()}
                    fr = set(torch.nonzero(free[gi]).flatten().tolist())
                    kept = []
                    for st in strays[gi]:
                        guess = st["p"] + st["d"]
                        near = [(float((obs[j] - guess).norm()), j) for j in obs]
                        if not near:
                            continue
                        dist, j = min(near)
                        if dist > STRAY_LINK:
                            continue
                        st["d"], st["p"] = obs[j] - st["p"], obs.pop(j)
                        st["cand"] &= fr
                        st["j"] = j
                        kept.append(st)
                    for j, zj in obs.items():                       # new strays
                        kept.append({"p": zj, "d": torch.zeros(3), "cand": set(fr), "j": j})
                    strays[gi] = []
                    for st in kept:
                        c = st["cand"] & fr
                        if len(c) == 1 and take[gi, (t := c.pop())] < 0:
                            take[gi, t] = st["j"]
                            reborn[gi, t] = True
                            fr.discard(t)
                        elif st["cand"]:
                            strays[gi].append(st)
                    union = set().union(*(st["cand"] for st in strays[gi])) & fr if strays[gi] else set()
                    if len(strays[gi]) > 1 and len(union) == len(strays[gi]):
                        # a closed set: as many strays as candidates, so each candidate owns one;
                        # pair them by distance to each track's predicted position
                        ts = sorted(union)
                        best = min(itertools.permutations(ts), key=lambda perm: sum(
                            float((st["p"] - p[gi, t]).norm()) if t in st["cand"] else 1e9
                            for st, t in zip(strays[gi], perm, strict=True)))
                        for st, t in zip(strays[gi], best, strict=True):
                            take[gi, t] = st["j"]
                            reborn[gi, t] = True
                        strays[gi] = []
                rb = reborn.reshape(n)
                if rb.any():
                    zr = torch.gather(z, 1, take.clamp(min=0)[..., None].expand(-1, -1, 3)).reshape(n, 3)
                    rows = torch.nonzero(rb).flatten()
                    trk.reset(rows, zr[rows], torch.full((len(rows), 3), SIGMA_OBS ** 2))
                    found[:, f] = rb
            got = take >= 0
            zt = torch.gather(z, 1, take.clamp(min=0)[..., None].expand(-1, -1, 3))
            trk.correct(zt.reshape(n, 3), (got & ~reborn).reshape(n))
            last = torch.where(got.reshape(n)[:, None], trk.p, last)
            took[:, f] = take.reshape(n)
            means[:, f], pvars[:, f] = trk.p, trk.P00
    visible = vis[:, T:]
    t_ = took[:, T:]
    correct = (t_ == own[:, None]) & visible
    swapped = (t_ >= 0) & (t_ != own[:, None]) & visible
    missed = (t_ == -1) & visible
    reap = visible & ~vis[:, T - 1:-1]                          # first visible frame after a gap
    # owned at the end: on its body's LAST visible frame, the track took that body's observation
    # (a track that lost its body earlier and coasted since does not count)
    last_vis = torch.where(visible, torch.arange(frames - T)[None].expand(n, -1),
                           torch.full_like(t_, -1)).amax(1)
    owned = (last_vis >= 0) & (t_[torch.arange(n), last_vis.clamp(min=0)] == own)
    nv, nr = visible.sum().item(), reap.sum().item()
    out = {"track_frames": int(nv), "reappearances": int(nr),
           "correct": (correct.sum() / nv).item(), "swapped": (swapped.sum() / nv).item(),
           "missed": (missed.sum() / nv).item(),
           "correct_after_gap": ((correct & reap).sum() / nr).item(),
           "swapped_after_gap": ((swapped & reap).sum() / nr).item(),
           "owned_at_end": owned.float().mean().item()}
    if eliminate:
        out["eliminations"] = (found.sum() / n).item()          # tracks restarted by elimination
    if impulse > 0:
        out["impulses"] = (pushed.sum() / n).item()            # impulse hypotheses taken, per track
    if states:
        out.update(took=took, means=means, pvars=pvars)
    return out


def results_md(rep: dict) -> str:
    L = ["# LeRealityNet multi-body results", "",
         f"Generated by `python -m lrn.multi` ({rep['date']}); every number is from `results/multi.json`. "
         f"Test: {rep['n_groups']} scenes x {rep['k']} bodies (group sim seed 2, noise seed 202), "
         f"{rep['frames']} frames; each body hidden for random 0.1-0.75 s gaps (about "
         f"{rep['hidden_frac'] * 100:.0f} % of its frames). Observations are unlabeled; association is "
         "greedy on NIS inside the 99 % gate. Each process model uses the noise scale tuned for it in "
         "`python -m lrn.loop` (`results/loop.json`).", "",
         "| process model | correct | swapped | missed | correct after a gap | swapped after a gap | "
         "tracks owned at the end |", "|---|---|---|---|---|---|---|"]
    head = L[-2:]

    def rows(key):
        for m in rep["models"]:
            r = m[key]
            L.append(f"| {m['name']} | {r['correct']:.3f} | {r['swapped']:.3f} | {r['missed']:.3f} | "
                     f"{r['correct_after_gap']:.3f} | {r['swapped_after_gap']:.3f} | "
                     f"{r['owned_at_end']:.3f} |")
    rows("result")
    if "impulse" in rep:
        rules = "the impulse hypothesis (s = {:g} m/s){}".format(
            rep["impulse"], " and the elimination rule" if rep.get("eliminate") else "")
        L += ["", f"The association uses {rules} (`docs/design.md`)."]
        if all("impulse_only" in m for m in rep["models"]):
            L += ["", "With the impulse hypothesis only, on the same scenes:", ""] + head
            rows("impulse_only")
        L += ["", "Without either (the association before 19 Nov 2026), on the same scenes:", ""] + head
        rows("without_impulse")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*",
                    help="checkpoints (default: out/models/*.pt, else the shipped release)")
    ap.add_argument("--groups", type=int, default=500)
    ap.add_argument("--impulse", type=float, default=IMPULSE,
                    help="the impulse hypothesis, m/s (0: off, and elimination off too)")
    ap.add_argument("--publish", action="store_true",
                    help="write results/multi.json and docs/results_multi.md (the published tables)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")
    ep = sim.simulate_groups(a.groups, K_BODIES, seed=2)
    es = EpisodeSet(ep, dev, noise_seed=202)
    vis = visibility(es.n, es.frames, seed=7)
    # each process model runs with the noise scale tuned for it on validation by lrn.loop
    loop_json = output_paths(a.publish, "loop")[0]
    if not loop_json.exists():
        flag = " --publish" if a.publish else ""
        raise SystemExit(f"{loop_json} not found: run `python -m lrn.loop{flag}` first "
                         "(it tunes each model's noise scale on validation)")
    tuned = {m["name"]: (m["tuned_key"], m["tuned"]) for m in json.loads(loop_json.read_text())["models"]}
    paths = model_paths(a.models)
    entries = [("cv", ConstantVelocity()), ("bal_g", Ballistic()), ("ca", QuadraticFit())]
    entries += [(p.stem, load(p, dev)) for p in paths]
    models = []
    for name, pred in entries:
        if name not in tuned:
            raise SystemExit(f"no tuned noise scale for {name} in {loop_json}: "
                             "run lrn.loop on the same models")
        key, val = tuned[name]
        kw = {"q_scale": val, "sigma_a": 1.0} if key == "q_scale" else {"q_scale": 1.0, "sigma_a": val}
        on = a.impulse > 0
        r = track(pred, es, vis, K_BODIES, impulse=a.impulse, eliminate=on and ELIMINATE, **kw)
        abl = {"impulse_only": track(pred, es, vis, K_BODIES, impulse=a.impulse, **kw),
               "without_impulse": track(pred, es, vis, K_BODIES, **kw)} if on else {}
        models.append({"name": name, "tuned_key": key, "tuned": val, "result": r} | abl)
        print(f"{name:>14s} correct {r['correct']:.3f} swapped {r['swapped']:.3f} missed {r['missed']:.3f} "
              f"after gap {r['correct_after_gap']:.3f} owned {r['owned_at_end']:.3f}", flush=True)
    rep = {"harness": "lrn.multi", "date": _dt.datetime.now().isoformat(timespec="minutes"),
           "n_groups": a.groups, "k": K_BODIES, "frames": es.frames}
    rep |= {"impulse": a.impulse, "eliminate": ELIMINATE} if a.impulse > 0 else {}
    rep |= {"hidden_frac": 1 - vis[:, T:].float().mean().item(), "models": models}
    js, md = output_paths(a.publish, "multi")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(ROOT)}, {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
