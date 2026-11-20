"""Hypotheses H1 and H2 of the reality-model position paper, tested on the LeRealityNet world.

    python -m lrn.hypotheses              # -> out/results/; --publish -> results/, docs/

H1, persistence improves prediction when observations are missing. The same process model in the
same filter, with three ways to handle a gap of K frames:
  persist   the filter keeps predicting through the gap; the history takes the predictions
  truncate  the state is not propagated: the estimate stays where it was last seen, with zero
            velocity (the covariance still grows as the model's prediction would, so the gate opens
            fairly); the history takes the held estimate, and a latent memory keeps being updated
            from that held state
  reset     at reappearance the whole state is discarded, latent memory included, and rebuilt from
            the new observations only (position = first new observation, velocity unknown)
Scored after the gap (frames r+1 .. r+10, r = reappearance): state error, the proper-scoring NLL
of each new observation under the filter's prediction, the 0.5 s open-loop forecast error from r+5
(continued from the loop's own state at r+5, with no further observations), and identity at r
against a look-alike 2-20 cm away (persist and truncate only; reset has no prior).

H2, predictive attribution improves continuity. Several bodies, unlabeled observations: association
by the predicted state versus the same association with each track's last corrected position (the
filter predicts and corrects identically in both). Each attribution mode gets its own noise scale,
tuned for the fraction of correct associations on separate validation scenes, so the static mode
is not held to the predicted mode's gate. Scored on ordinary scenes and on scenes where
half the bodies receive one unexpected push (the draft's "failures under unexpected interventions").
A third row adds the impulse hypothesis to the predicted mode (lrn.multi, same noise scale): a track
that suddenly finds nothing may take a leftover observation reachable by an unknown push. A fourth
adds the elimination rule: a body lost while hidden is found again by ruling out the other tracks.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math

import torch

from . import sim
from .data import EpisodeSet
from .loop import DISTRACTOR_CM, GATE_99, Tracker
from .model import OUT, load, model_paths, output_paths
from .multi import ELIMINATE, IMPULSE, K_BODIES, track, visibility
from .predict import SIGMA_OBS, ConstantVelocity, T

GAPS = (15, 30, 60)
AFTER = 10                      # frames scored after reappearance
FORECAST_AT = 5                 # the 0.5 s forecast starts at r + 5
ROOT = OUT.parent


def h1_run(pred, es: EpisodeSet, K: int, mode: str, q_scale: float, sigma_a: float, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed * 1000 + K)
    n = es.n
    hi = es.frames - K - 2 - AFTER - 30
    g0 = torch.randint(T + 8, hi + 1, (n,), generator=gen)        # last frame seen before the gap
    r = g0 + K + 1                                                 # reappearance
    trk = Tracker(pred, es.obs[:, :T], es.scene, q_scale, sigma_a)
    i = torch.arange(n)
    stop = int(r.max()) + AFTER + 1
    post_err = torch.zeros(n, AFTER)
    nll = torch.zeros(n, AFTER)
    prior_r = torch.zeros(n, 3)
    var_r = torch.zeros(n, 3)
    snap = None                                                    # the loop's state at r + FORECAST_AT
    with torch.no_grad():
        for f in range(T, stop):
            hidden = (f > g0) & (f < r)
            p_before = trk.p.clone()
            hist_before = trk.hist.clone()
            trk.predict()
            if mode == "truncate":                                 # hold the estimate through the gap
                trk.p = torch.where(hidden[:, None], p_before, trk.p)
                trk.v = torch.where(hidden[:, None], torch.zeros_like(trk.v), trk.v)
            if mode == "reset" and bool((f == r).any()):           # discard the state, restart from z_r
                fresh = (f == r)[:, None]
                z = es.obs[:, f]
                trk.p = torch.where(fresh, z, trk.p)
                trk.v = torch.where(fresh, torch.zeros_like(trk.v), trk.v)
                trk.P00 = torch.where(fresh, torch.full_like(trk.P00, SIGMA_OBS ** 2), trk.P00)
                trk.P01 = torch.where(fresh, torch.zeros_like(trk.P01), trk.P01)
                trk.P11 = torch.where(fresh, torch.ones_like(trk.P11), trk.P11)   # velocity unknown: 1 m/s
                trk.hist = torch.where(fresh[:, :, None], z[:, None].expand(-1, T, -1), trk.hist)
                if trk.recurrent:
                    trk.h = torch.where(fresh, pred.init_latent(n, trk.h.device), trk.h)
            at_r = f == r
            prior_r = torch.where(at_r[:, None], trk.p, prior_r)
            var_r = torch.where(at_r[:, None], trk.P00 + SIGMA_OBS ** 2, var_r)
            k = f - r - 1                                          # 0 .. AFTER-1 after reappearance
            scored = (k >= 0) & (k < AFTER)
            if scored.any():
                z = es.obs[:, f]
                S = trk.P00 + SIGMA_OBS ** 2
                step_nll = (0.5 * (z - trk.p) ** 2 / S + 0.5 * torch.log(2 * math.pi * S)).sum(-1)
                nll[i[scored], k[scored]] = step_nll[scored]
            z = es.obs[:, f]
            already = (f == r) if mode == "reset" else torch.zeros_like(hidden)   # z_r is the new state
            trk.correct(z, ~hidden & ~already)
            if mode == "truncate":
                trk.hist = torch.where(hidden[:, None, None],
                                       torch.cat([hist_before[:, 1:], p_before[:, None]], 1), trk.hist)
            if scored.any():
                post_err[i[scored], k[scored]] = (trk.p - es.pos[:, f]).norm(dim=-1)[scored]
            fc = f == r + FORECAST_AT
            snap = snapshot(trk, fc, snap)
        mean = forecast_from(trk, snap, 30)
    t_fc = r + FORECAST_AT + 30
    fc_err = (mean[:, -1] - es.pos[i, t_fc]).norm(dim=-1)
    out = {"post_err_mm": post_err.mean(1).median().item() * 1e3,
           "nll_per_obs": nll.mean().item(),
           "forecast_0p5s_mm": fc_err.median().item() * 1e3}
    if mode != "reset":
        z = es.obs[i, r]
        d = torch.exp(torch.empty(n).uniform_(math.log(DISTRACTOR_CM[0]), math.log(DISTRACTOR_CM[1]),
                                              generator=gen)) / 100
        ang = torch.empty(n).uniform_(0, 2 * math.pi, generator=gen)
        zd = z + torch.stack([d * torch.cos(ang), d * torch.sin(ang), torch.zeros_like(d)], -1)
        nt = ((z - prior_r) ** 2 / var_r).sum(-1)
        nd = ((zd - prior_r) ** 2 / var_r).sum(-1)
        out["identity"] = ((nt < GATE_99) & (nt < nd)).float().mean().item()
        out["err_at_reappearance_mm"] = (prior_r - es.pos[i, r]).norm(dim=-1).median().item() * 1e3
    return out


STATE = ("p", "v", "P00", "P01", "P11", "hist", "h")


def snapshot(trk: Tracker, where: torch.Tensor, snap: dict | None) -> dict:
    """Copy the tracker's state for the rows in `where` (each trajectory at its own frame)."""
    snap = snap or {k: getattr(trk, k).clone() for k in STATE if hasattr(trk, k)}
    for k in snap:
        cur = getattr(trk, k)
        m = where.reshape(-1, *([1] * (cur.dim() - 1)))
        snap[k] = torch.where(m, cur, snap[k])
    return snap


def forecast_from(trk: Tracker, snap: dict, horizon: int) -> torch.Tensor:
    """Continue the loop open-loop from a snapshot of its own state. -> (B, 3) position at horizon."""
    for k, v in snap.items():
        setattr(trk, k, v.clone())
    unseen = torch.zeros(len(trk.p), dtype=torch.bool)
    for _ in range(horizon):
        trk.predict()
        trk.correct(trk.p, unseen)
    return trk.p[:, None]


def tune_attribution(pred, key: str, attribution: str, esv, visv) -> float:
    grid = (1, 2, 4, 8, 16, 32, 64, 128) if key == "q_scale" else (1, 3, 10, 30, 100, 300)
    best, best_score = grid[0], -1.0
    for g in grid:
        kw = {"q_scale": g, "sigma_a": 1.0} if key == "q_scale" else {"q_scale": 1.0, "sigma_a": g}
        score = track(pred, esv, visv, K_BODIES, attribution=attribution, **kw)["correct"]
        if score > best_score + 1e-3:
            best, best_score = g, score
    return best


def results_md(rep: dict) -> str:
    L = ["# Hypotheses H1 and H2 (reality-model position paper, section 6)", "",
         f"Generated by `python -m lrn.hypotheses` ({rep['date']}); every number is from "
         "`results/hypotheses.json`. Same test sets and seeds as `lrn.loop` and `lrn.multi`. H1 uses "
         "the noise scale tuned in `lrn.loop`; H2 tunes one scale per attribution mode on separate "
         "validation scenes.", "",
         "## H1: persistence improves prediction when observations are missing", "",
         f"After a gap of K frames, frames r+1..r+{AFTER}: state error (median of the per-trajectory "
         "mean, mm), NLL per observation (proper scoring, nats, lower is better), 0.5 s forecast error "
         f"from r+{FORECAST_AT} (median, mm), identity at reappearance.", ""]
    for m in rep["h1"]:
        L += [f"### {m['name']}", "", "| K | mode | state error | NLL / obs | 0.5 s forecast | identity |",
              "|---|---|---|---|---|---|"]
        for K in GAPS:
            for mode in ("persist", "truncate", "reset"):
                r = m["results"][str(K)][mode]
                ident = f"{r['identity']:.3f}" if "identity" in r else "n/a"
                L.append(f"| {K} ({K / sim.FPS:.2f} s) | {mode} | {r['post_err_mm']:.2f} | "
                         f"{r['nll_per_obs']:.2f} | {r['forecast_0p5s_mm']:.1f} | {ident} |")
        L.append("")
    L += ["## H2: predictive attribution improves continuity", "",
          "Several bodies, unlabeled observations. Attribution by the predicted state versus by each "
          "track's last corrected position; the filter is otherwise identical. Rows marked "
          "\"+ impulse\" add the impulse hypothesis to the predicted attribution, rows marked "
          "\"+ elimination\" the elimination rule as well (`lrn.multi`, `docs/design.md`).", "",
          "| process model | scenes | attribution | noise scale | correct | swapped | missed "
          "| owned at end |",
          "|---|---|---|---|---|---|---|---|"]
    for row in rep["h2"]:
        r = row["result"]
        att = (row["attribution"] + (f" + impulse {row['impulse']:g} m/s" if row.get("impulse") else "")
               + (" + elimination" if row.get("eliminate") else ""))
        L.append(f"| {row['name']} | {row['scenes']} | {att} | {row['tuned']:g} | "
                 f"{r['correct']:.3f} | "
                 f"{r['swapped']:.3f} | {r['missed']:.3f} | {r['owned_at_end']:.3f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="checkpoints (default: out/models, else the shipped release)")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--groups", type=int, default=500)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")
    loop_json = output_paths(a.publish, "loop")[0]
    if not loop_json.exists():
        raise SystemExit(f"{loop_json} not found: run lrn.loop first (it tunes the noise scales)")
    tuned = {m["name"]: (m["tuned_key"], m["tuned"]) for m in json.loads(loop_json.read_text())["models"]}
    missing = [p.stem for p in model_paths(a.models) if p.stem not in tuned]
    if missing:
        raise SystemExit(f"no tuned noise scale for {missing} in {loop_json}: "
                         "run lrn.loop on the same models")
    entries = [("cv", ConstantVelocity())] + [(p.stem, load(p, dev)) for p in model_paths(a.models)]
    es = EpisodeSet(sim.simulate(a.n_test, seed=2), dev, noise_seed=202)
    h1 = []
    for name, pred in entries:
        key, val = tuned[name]
        kw = {"q_scale": val, "sigma_a": 1.0} if key == "q_scale" else {"q_scale": 1.0, "sigma_a": val}
        res = {str(K): {mode: h1_run(pred, es, K, mode, **kw) for mode in ("persist", "truncate", "reset")}
               for K in GAPS}
        h1.append({"name": name, "results": res})
        print(name, {K: {m: round(v["post_err_mm"], 2) for m, v in r.items()} for K, r in res.items()},
              flush=True)
    h2 = []
    esv = EpisodeSet(sim.simulate_groups(300, K_BODIES, seed=12), dev, noise_seed=112)   # validation
    visv = visibility(esv.n, esv.frames, seed=17)
    scale = {(name, att): tune_attribution(pred, tuned[name][0], att, esv, visv)
             for name, pred in entries for att in ("predicted", "static")}
    print("H2 noise scales tuned on validation:", scale, flush=True)
    for scenes, kick in (("ordinary", 0.0), ("pushed", 0.5)):
        ep = sim.simulate_groups(a.groups, K_BODIES, seed=2, kick_frac=kick)
        esg = EpisodeSet(ep, dev, noise_seed=202)
        vis = visibility(esg.n, esg.frames, seed=7)
        for name, pred in entries:
            key = tuned[name][0]
            for attribution, imp, el in (("predicted", 0.0, False), ("static", 0.0, False),
                                         ("predicted", IMPULSE, False), ("predicted", IMPULSE, ELIMINATE)):
                val = scale[(name, attribution)]
                kw = ({"q_scale": val, "sigma_a": 1.0} if key == "q_scale"
                      else {"q_scale": 1.0, "sigma_a": val})
                r = track(pred, esg, vis, K_BODIES, attribution=attribution, impulse=imp, eliminate=el,
                          **kw)
                h2.append({"name": name, "scenes": scenes, "attribution": attribution, "tuned": val,
                           "result": r}
                          | ({"impulse": imp} if imp else {}) | ({"eliminate": el} if el else {}))
                tag = ("+ impulse" if imp else "") + (" + elimination" if el else "")
                print(f"H2 {name:>12s} {scenes:>8s} {attribution:>9s} {tag:23s} "
                      f"correct {r['correct']:.3f} swapped {r['swapped']:.3f}", flush=True)
    rep = {"harness": "lrn.hypotheses", "date": _dt.datetime.now().isoformat(timespec="minutes"),
           "gaps": GAPS, "h1": h1, "h2": h2}
    js, md = output_paths(a.publish, "hypotheses")
    js.write_text(json.dumps(rep, indent=1))
    md.write_text(results_md(rep))
    print(f"-> {js.relative_to(ROOT)}, {md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
