"""Experiment E5 (papers/self-training-physical-ai): a hybrid process model, contacts applied explicitly.

    python -m lrn.e5 sim                          # the protocol-matched simulated benchmark -> e5_sim.json
    python -m lrn.e5 real TAKES_DIR --object eggs|balls          # E4's days and test set -> e5_<object>.json
    python -m lrn.e5 report [--publish]           # the tables and the predictions
    ... --variant e5b                             # E5b: the hybrid with the resting threshold (v5hybr)

The hybrid (`train --contacts`, lrn.loop.Tracker.contact) reflects a body off the rails and the support
in the filter, with a restitution and two offsets per installation; the network models what remains.
On the real takes the contact parameters are identified on the training day (the observation
likelihood, every weight frozen). Every arm is scored as in E4 and its errors split into the windows
with an abrupt change and the rest (the contact split, docs/results_contact_split.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import CHECKPOINTS, OUT, load
from .predict import ConstantVelocity

H = 15                        # camera frames: the 0.5 s forecast at 30 fps
ABRUPT = 1.5                  # m/s^2: the smoothed acceleration that marks a window as abrupt
SEEDS = (0, 1)
RESULTS = OUT / "results"
# the variant run: E5 (the hybrid as first built) or E5b (with the simulator's resting threshold)
VARIANTS = {"e5": {"hybrid": "v5hyb", "rest": False}, "e5b": {"hybrid": "v5hybr", "rest": True}}


def variant(name: str) -> dict:
    """The variant's settings: its name, the hybrid's checkpoint prefix, the resting threshold."""
    return {"name": name, **VARIANTS[name]}


# --- the window labels (shared with scripts/contact_error_split.py) ------------------------------

def starts(frames: np.ndarray) -> list[int]:
    """The forecast start frames of a real track, in the order lrn.take.track emits them."""
    seen = set(frames.tolist())
    first, last = int(frames[0]), int(frames[-1])
    return [f for f in range(first + 1, last + 1) if f in seen and f - first >= 10 and f + H <= last
            and f + H in seen]


def acceleration(z: np.ndarray, fps: float) -> np.ndarray:
    """(F, 3) positions at every frame -> (F,) the magnitude of the smoothed acceleration (5-frame
    box filter on the velocity and on the acceleration)."""
    dt, ker = 1 / fps, np.ones(5) / 5
    v = np.stack([np.convolve(np.gradient(z[:, a], dt), ker, "same") for a in range(3)], 1)
    return np.linalg.norm(np.stack([np.convolve(np.gradient(v[:, a], dt), ker, "same") for a in range(3)], 1),
                          axis=1)


def labels(t, half: float, fps: float) -> dict[int, dict]:
    """A real track's forecast windows, labelled from its observations (interpolated over gaps):
    rail (within 10 mm of a rail, or a lateral reversal near one), vertical (the centre 10 mm above
    its resting height), contact (either) and abrupt (smoothed acceleration above ABRUPT)."""
    f = t.frames
    ff = np.arange(f[0], f[-1] + 1)
    z = np.stack([np.interp(ff, f, t.z[:, a].astype(float)) for a in range(3)], 1)
    dt = 1 / fps
    r = float(np.mean(t.extent[:2]))
    gap = half - np.abs(z[:, 1]) - r if half > 0.08 else np.full(len(ff), np.inf)
    rev = np.zeros(len(ff), bool)
    for k in range(5, len(ff) - 5):
        vin = np.polyfit(np.arange(5) * dt, z[k - 5:k, 1], 1)[0]
        vout = np.polyfit(np.arange(5) * dt, z[k + 1:k + 6, 1], 1)[0]
        rev[k] = vin * vout < 0 and min(abs(vin), abs(vout)) > 0.05 and gap[k] < 0.02
    air = z[:, 2] > np.quantile(z[:, 2], 0.2) + 0.010
    acc = acceleration(z, fps)
    out = {}
    for s in starts(f):
        w = slice(s - ff[0], s - ff[0] + H + 1)
        rail = bool((gap[w] < 0.010).any() or rev[w].any())
        vert = bool(air[w].any())
        out[s] = {"rail": rail, "vertical": vert, "contact": rail or vert,
                  "abrupt": bool((acc[w] > ABRUPT).any())}
    return out


def split_scores(ref: list[np.ndarray], errs: list[np.ndarray], masks: list[np.ndarray]) -> dict:
    """Per subset (abrupt, rest): p50 and the paired interval against ref (both per track)."""
    from .tracklets import paired_bootstrap
    out = {}
    for k, sel in (("abrupt", lambda m: m), ("rest", lambda m: ~m)):
        e = [x[sel(m)] for x, m in zip(errs, masks, strict=True)]
        cat = np.concatenate([x for x in e if len(x)]) * 1e3
        out[k] = {"n": int(len(cat)), "p50_mm": float(np.median(cat)), "p90_mm": float(np.quantile(cat, 0.9))}
        if ref is not errs:
            out[k]["vs_ref"] = paired_bootstrap([x[sel(m)] for x, m in zip(ref, masks, strict=True)], e)
    return out


# --- simulation ----------------------------------------------------------------------------------

def run_sim(name: str = "e5") -> dict:
    V = variant(name)
    from .sim2real import matched_errors, matched_set
    from .tracklets import Q_SCALE_GRID, SIGMA_A_GRID, noise_kw
    tune_set, test_set = matched_set(3000, 7, physics=("e",)), matched_set(6000, 8, physics=("e",))
    acc = np.stack([acceleration(x, 30.0) for x in test_set["truth"]])           # (B, F) on the truth
    F = acc.shape[1]
    win = np.stack([np.lib.stride_tricks.sliding_window_view(np.pad(a, (0, H)), H + 1)[:F] for a in acc])
    abrupt_at = (win > ABRUPT).any(-1)                                              # (B, F): window from f
    models = {"constant velocity": ConstantVelocity()}
    for s in SEEDS:
        models[f"v3 s{s}"] = load(str(CHECKPOINTS / f"v3_s{s}.pt"), torch.device("cpu"))
        models[f"hybrid s{s}"] = load(str(OUT / "models" / f"{V['hybrid']}_s{s}.pt"), torch.device("cpu"))
    rep = {"tracks": int(len(test_set["obs"])), "abrupt_frac": None, "rows": {}}
    errs = {}
    for name, m in models.items():
        cv = isinstance(m, ConstantVelocity)
        key, grid = ("sigma_a", SIGMA_A_GRID) if cv else ("q_scale", Q_SCALE_GRID)
        sc = {g: float(np.nanmedian(matched_errors(m, tune_set, noise_kw(key, g)))) for g in grid}
        best = min(sc, key=sc.get)
        e = matched_errors(m, test_set, noise_kw(key, best))
        errs[name] = e
        rep["rows"][name] = {key: best}
        print(f"{name}: tuned {key} {best}, p50 {np.nanmedian(e) * 1e3:.1f} mm", flush=True)
    ok = ~np.isnan(errs["v3 s0"])
    rep["abrupt_frac"] = float(abrupt_at[ok].mean())
    per = lambda e: [e[b][ok[b]] for b in range(len(e))]                            # noqa: E731
    masks = [abrupt_at[b][ok[b]] for b in range(len(ok))]
    for name, e in errs.items():
        ref = per(errs["v3 s0" if not name.endswith("s1") else "v3 s1"])
        rep["rows"][name].update(split_scores(ref, per(e), masks))
    # the frame-rate check: no drift, scored on the truth, observed every model step or every other one
    rep["frame_rate"] = {}
    for sub in (1, 2):
        d = matched_set(1500, 8, physics=("e",), drift_std=0.0, sub=sub)
        for name, m in models.items():
            if isinstance(m, ConstantVelocity):
                continue
            rep["frame_rate"].setdefault(name, {})[f"{60 // sub} Hz"] = min(
                float(np.nanmedian(matched_errors(m, d, noise_kw("q_scale", q), against="truth"))) * 1e3
                for q in (4, 8, 16, 32))
    print("frame rate check (p50 vs truth, mm):", rep["frame_rate"], flush=True)
    return rep


# --- real takes ----------------------------------------------------------------------------------

def offsets_from_tracks(tracks, half: float) -> tuple[float, float]:
    """The contact geometry as the sensor sees it, from the training day's observations: (rail
    offset, support offset) in m. Support: the median over tracks of the 20th-percentile height minus
    the radius. Rail: the median closest approach past the measured rail (tracks that come within 2 cm)."""
    sup = float(np.median([np.quantile(t.z[:, 2], 0.2) - np.mean(t.extent[:2]) for t in tracks]))
    gaps = [float((half - np.abs(t.z[:, 1]) - np.mean(t.extent[:2])).min()) for t in tracks]
    near = [g for g in gaps if g < 0.02]
    rail = max(0.0, -float(np.median(near))) if near else 0.0
    return rail, sup


def with_contacts(src: Path, dst: Path, rest: bool = False) -> Path:
    """A copy of a checkpoint that runs with the contact layer (v3 without retraining); rest: with the
    resting threshold (E5b)."""
    ck = torch.load(src, map_location="cpu", weights_only=True)
    ck["contacts"], ck["contact_rest"] = True, rest
    torch.save(ck, dst)
    return dst


def run_real(root: Path, obj: str, name: str = "e5") -> dict:
    V = variant(name)
    from .e4 import OBJECTS, DayObs, load_day
    from .selfsup import E_LOGIT_DEFAULT, fine_tune, from_sim
    from .sim import simulate
    from .tracklets import Q_SCALE_GRID, SIGMA_A_GRID, noise_kw, track_errors, tune
    cfg = OBJECTS[obj]
    allowed = set((root / "logs" / cfg["list"]).read_text().split())
    data = {k: load_day(root, d, allowed) for k, d in cfg["days"].items()}
    tr_tracks, tr_frames, tr_args, _ = data["train"]
    te_tracks, te_frames, te_args, _ = data["test"]
    frames_of = {**tr_frames, **data["val"][1], **te_frames}
    masks = []
    for t in te_tracks:
        L = labels(t, te_args[1], te_args[3])
        masks.append(np.array([x["abrupt"] for x in L.values()], bool))
    rail0, sup0 = offsets_from_tracks(tr_tracks, tr_args[1])
    print(f"{obj}: {len(te_tracks)} test tracks, abrupt {np.concatenate(masks).mean() * 100:.0f} %; starting "
          f"offsets rail {rail0 * 1e3:.1f} mm, support {sup0 * 1e3:.1f} mm", flush=True)
    obs = DayObs((tr_tracks, tr_frames, tr_args), data["val"][:3])

    def score(net, key="q_scale", grid=Q_SCALE_GRID):
        torch.set_grad_enabled(False)
        best, _ = tune(tr_tracks, frames_of, net, key, grid, *tr_args)
        errs = track_errors(te_tracks, frames_of, net, noise_kw(key, best), *te_args)
        for e, m in zip(errs, masks, strict=True):
            assert len(e) == len(m)
        return {key: best, "errors": [e.tolist() for e in errs]}

    def identify(ckpt: Path, tag: str):
        torch.set_grad_enabled(True)
        init = torch.tensor([[E_LOGIT_DEFAULT, E_LOGIT_DEFAULT, 100 * rail0, 100 * sup0]])
        net, path = fine_tune(str(ckpt), obs.seqs, steps=600, batch=64, lr=2e-2, seed=0, tag=tag,
                              validate=obs.validate, every=100, mode="contact", phys_init=init)
        t = net.e_table[0].detach()
        par = {"e_rail": float(torch.sigmoid(t[0])), "e_support": float(torch.sigmoid(t[1])),
               "rail_offset_mm": float(10 * t[2]), "support_offset_mm": float(10 * t[3])}
        print(f"[{tag}] identified {par}", flush=True)
        return net, path, par

    out = RESULTS / f"{V['name']}_{obj}.json"
    rep = json.loads(out.read_text()) if out.exists() else {"object": obj, "rows": {}, "params": {}}
    first = RESULTS / f"e5_{obj}.json"               # the arms without a hybrid are shared with E5
    if V["name"] != "e5" and first.exists():
        for k in ("constant velocity", "v3 s0", "v3 s1"):
            if k in json.loads(first.read_text())["rows"]:
                rep["rows"].setdefault(k, json.loads(first.read_text())["rows"][k])
    rep["start_offsets_mm"] = {"rail": rail0 * 1e3, "support": sup0 * 1e3}

    rep["masks"] = [m.tolist() for m in masks]

    def save():
        out.write_text(json.dumps(rep))

    def arm(name, make):
        if name in rep["rows"]:
            return
        net = make()
        rep["rows"][name] = score(net) if not isinstance(net, ConstantVelocity) else score(net, "sigma_a",
                                                                                            SIGMA_A_GRID)
        save()
    arm("constant velocity", ConstantVelocity)
    mix = None
    for s in SEEDS:
        arm(f"v3 s{s}", lambda s=s: load(str(CHECKPOINTS / f"v3_s{s}.pt"), torch.device("cpu")))

        def v3c(s=s):
            src = with_contacts(CHECKPOINTS / f"v3_s{s}.pt",
                                OUT / "models" / f"v3contacts_{V['name']}_s{s}.pt", V["rest"])
            net, _, rep["params"][f"v3 + contacts s{s}"] = identify(src, f"{V['name']}_{obj}_v3contacts_s{s}")
            return net
        arm(f"v3 + contacts s{s}", v3c)
    for s in SEEDS:
        # still training: never score a partial model
        if not (OUT / "models" / f"{V['hybrid']}_s{s}.json").exists():
            print(f"{V['hybrid']}_s{s} not finished: the hybrid arms wait", flush=True)
            return rep
    for s in SEEDS:
        hyb_path = OUT / "models" / f"{V['name']}_{obj}_hybrid_s{s}.pt"

        def hyb(s=s):
            net, _, rep["params"][f"hybrid s{s}"] = identify(OUT / "models" / f"{V['hybrid']}_s{s}.pt",
                                                             f"{V['name']}_{obj}_hybrid_s{s}")
            return net
        arm(f"hybrid s{s}", hyb)

        def hyb_anchored(s=s, hyb_path=hyb_path):
            nonlocal mix
            if mix is None:
                mix = from_sim(simulate(2000, seed=0, world="v1"), noise=0.003, every=round(60 / tr_args[3]))
            torch.set_grad_enabled(True)
            net, _ = fine_tune(str(hyb_path), obs.seqs, steps=2000, batch=64, lr=1e-4, seed=s,
                               tag=f"{V['name']}_{obj}_hybrid_anchored_s{s}", validate=obs.validate,
                               every=250, mix=mix, mix_weight=1.0)
            return net
        arm(f"hybrid, data-anchored fine-tune s{s}", hyb_anchored)
    e4 = json.loads((RESULTS / f"e4_{obj}.json").read_text())
    for s in SEEDS:
        rep["rows"][f"E4 self-trained s{s}"] = {
            "errors": e4["rows"][f"self-trained on the training day, s{s}"]["errors"]}
    save()
    return rep


# --- report --------------------------------------------------------------------------------------

def real_tables(rep: dict) -> dict:
    masks = [np.asarray(m, bool) for m in rep["masks"]]
    E = {k: [np.asarray(x) for x in r["errors"]] for k, r in rep["rows"].items()}
    out = {}
    for k, e in E.items():
        ref = E["v3 s1" if k.endswith("s1") else "v3 s0"]
        out[k] = split_scores(ref, e, masks)
    for s in SEEDS:                                         # predictions 3 and 4
        for t in SEEDS:
            out[f"hybrid s{s}"][f"vs_self_s{t}"] = split_scores(E[f"E4 self-trained s{t}"], E[f"hybrid s{s}"],
                                                                masks)
        out[f"hybrid, data-anchored fine-tune s{s}"]["vs_hybrid"] = split_scores(
            E[f"hybrid s{s}"], E[f"hybrid, data-anchored fine-tune s{s}"], masks)
    return out


def verdicts(sim: dict | None, real: dict) -> dict:
    lo = lambda r, k="vs_ref": r[k]["p50_diff_ci_mm"][0]                      # noqa: E731
    hi = lambda r, k="vs_ref": r[k]["p50_diff_ci_mm"][1]                      # noqa: E731
    v = {}
    if sim:
        rows = sim["rows"]
        v["1 (sim) hybrid beats v3 on abrupt, not worse on the rest"] = all(
            hi(rows[f"hybrid s{s}"]["abrupt"]) < 0 and lo(rows[f"hybrid s{s}"]["rest"]) <= 0 for s in SEEDS)
    if real:
        T = {o: real_tables(r) for o, r in real.items()}
        v["2 (real) hybrid beats v3 on abrupt, not worse on the rest, both objects"] = all(
            hi(T[o][f"hybrid s{s}"]["abrupt"]) < 0 and lo(T[o][f"hybrid s{s}"]["rest"]) <= 0
            for o in T for s in SEEDS)
        v["3 hybrid ties or beats a self-trained model on abrupt, each object"] = all(
            any(lo(T[o][f"hybrid s{s}"][f"vs_self_s{t}"]["abrupt"]) <= 0 for s in SEEDS for t in SEEDS)
            for o in T)
        v["4 the anchored fine-tune beats the hybrid on abrupt"] = all(
            hi(T[o][f"hybrid, data-anchored fine-tune s{s}"]["vs_hybrid"]["abrupt"]) < 0
            for o in T for s in SEEDS)
        v["5 v3 + contacts beats v3 on abrupt"] = all(
            hi(T[o][f"v3 + contacts s{s}"]["abrupt"]) < 0 for o in T for s in SEEDS)
    return v


def report(publish: bool, name: str = "e5") -> None:
    n = name
    sim = (json.loads((RESULTS / f"{n}_sim.json").read_text()) if (RESULTS / f"{n}_sim.json").exists()
           else None)
    real = {o: json.loads((RESULTS / f"{n}_{o}.json").read_text()) for o in ("eggs", "balls")
            if (RESULTS / f"{n}_{o}.json").exists()}
    real = {o: r for o, r in real.items() if "E4 self-trained s1" in r["rows"]}     # complete runs only
    ci = lambda r, k="vs_ref": (f"[{r[k]['p50_diff_ci_mm'][0]:+.1f}, {r[k]['p50_diff_ci_mm'][1]:+.1f}]"   # noqa: E731
                                if k in r else "-")
    title = {"e5": "E5: a hybrid process model, contacts applied explicitly",
             "e5b": "E5b: the hybrid with the simulator's resting threshold"}[n]
    L = [f"# {title}", "",
         f"Generated by `python -m lrn.e5 report --variant {n}`. Pre-registered in "
         "`papers/self-training-physical-ai/experiments/plan.md` (E5). Median 0.5 s forecast error (p50, mm) "
         "on the windows with an abrupt change (smoothed acceleration above 1.5 m/s²) and on the rest; "
         "intervals: paired bootstrap 95 % over tracks against v3 of the same seed (negative: better).", ""]
    if sim:
        L += [f"## Simulation (protocol-matched benchmark, {sim['tracks']} tracks, true restitution given; "
              f"{sim['abrupt_frac'] * 100:.0f} % of forecasts abrupt)", "",
              "| model | abrupt p50 | vs v3 | rest p50 | vs v3 |", "|---|---|---|---|---|"]
        for k, r in sim["rows"].items():
            L.append(f"| {k} | {r['abrupt']['p50_mm']:.1f} | {ci(r['abrupt'])} | {r['rest']['p50_mm']:.1f} | "
                     f"{ci(r['rest'])} |")
        if "frame_rate" in sim:
            L += ["", "Frame-rate check (no drift, scored on the truth, p50 mm): " + "; ".join(
                f"{k} {r['60 Hz']:.1f} at 60 Hz, {r['30 Hz']:.1f} at 30 Hz"
                for k, r in sim["frame_rate"].items()) + "."]
        L.append("")
    for o, r in real.items():
        T = real_tables(r)
        n0 = T["v3 s0"]
        L += [f"## Real: {o} (test day 23 Sep; {n0['abrupt']['n']} abrupt and "
              f"{n0['rest']['n']} other forecasts)", "",
              "| model | abrupt p50 | vs v3 | rest p50 | vs v3 |", "|---|---|---|---|---|"]
        for k, t in T.items():
            L.append(f"| {k} | {t['abrupt']['p50_mm']:.1f} | {ci(t['abrupt'])} | {t['rest']['p50_mm']:.1f} | "
                     f"{ci(t['rest'])} |")
        L += ["", "Identified contact parameters (training day): " + "; ".join(
            f"{k}: e rail {p['e_rail']:.2f}, e support {p['e_support']:.2f}, "
            f"rail offset {p['rail_offset_mm']:.1f} mm, "
            f"support offset {p['support_offset_mm']:.1f} mm" for k, p in r["params"].items()) + ".", ""]
        L += ["Hybrid against E4's self-trained models, abrupt windows: " + "; ".join(
            f"hybrid s{s} vs self-trained s{t} {ci(T[f'hybrid s{s}'][f'vs_self_s{t}']['abrupt'])}"
            for s in SEEDS for t in SEEDS) + ".", ""]
    L += ["**Predictions** (set before the runs):", ""] + [
        f"- {k}: **{'holds' if x else 'fails'}**" for k, x in verdicts(sim, real).items()]
    md = (Path(__file__).resolve().parent.parent / "docs" if publish else RESULTS) / f"results_{n}.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("sim", "real", "report"))
    ap.add_argument("takes", nargs="?")
    ap.add_argument("--object", choices=("eggs", "balls"), default="eggs")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--variant", choices=tuple(VARIANTS), default="e5")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.what == "sim":
        rep = run_sim(a.variant)
        (RESULTS / f"{a.variant}_sim.json").write_text(json.dumps(rep))
    elif a.what == "real":
        run_real(Path(a.takes), a.object, a.variant)
    report(a.publish, a.variant)


if __name__ == "__main__":
    main()
