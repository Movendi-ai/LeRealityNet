"""Where the real-take forecast errors are: 0.5 s forecasts whose window holds a contact, against those
in free motion. Reuses E4's saved errors (out/results/e4_<object>.json, the test day), no new runs.

    python scripts/contact_error_split.py ~/dev/Movendi/conveyor-takes-sep

Each forecast starts at an observed frame f and is scored at f + 15 (0.5 s at 30 fps). Its window
[f, f + 15] is labelled from the observed track (interpolated over gaps, never the model):
- rail: the object comes within 10 mm of a rail (the gap between its side and the rail), or its lateral
  velocity reverses (> 0.05 m/s either side, 5-frame fits) near one (within 20 mm);
- vertical: its centre rises more than 10 mm above the track's resting height (the 20th percentile), so
  it is in the air or landing;
- abrupt: its smoothed acceleration exceeds 1.5 m/s^2 anywhere in the window (any non-smooth event:
  contacts, a hand, a ball meeting another);
- free: none of these.
A forecast can be both rail and vertical; "contact" is rail or vertical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from lrn.e4 import OBJECTS, load_day
from lrn.model import OUT
from lrn.tracklets import paired_bootstrap

H = 15                        # frames: 0.5 s at 30 fps


def starts(frames: np.ndarray) -> list[int]:
    """The forecast start frames, in the order lrn.take.track emits them."""
    seen = set(frames.tolist())
    first, last = int(frames[0]), int(frames[-1])
    return [f for f in range(first + 1, last + 1) if f in seen and f - first >= 10 and f + H <= last
            and f + H in seen]


def labels(t, half: float, fps: float) -> dict[int, dict]:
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
    ker = np.ones(5) / 5
    v = np.stack([np.convolve(np.gradient(z[:, a], dt), ker, "same") for a in range(3)], 1)
    acc = np.linalg.norm(np.stack([np.convolve(np.gradient(v[:, a], dt), ker, "same") for a in range(3)], 1), axis=1)
    out = {}
    for s in starts(f):
        w = slice(s - ff[0], s - ff[0] + H + 1)
        rail = bool((gap[w] < 0.010).any() or rev[w].any())
        vert = bool(air[w].any())
        out[s] = {"rail": rail, "vertical": vert, "contact": rail or vert, "abrupt": bool((acc[w] > 1.5).any())}
    return out


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "dev/Movendi/conveyor-takes-sep")
    report = {}
    for obj, cfg in OBJECTS.items():
        allowed = set((root / "logs" / cfg["list"]).read_text().split())
        tracks, _, args, _ = load_day(root, cfg["days"]["test"], allowed)
        half, fps = args[1], args[3]
        rep = json.loads((OUT / "results" / f"e4_{obj}.json").read_text())
        lab, per_track = [], []
        for t, e in zip(tracks, rep["rows"]["v3"]["errors"], strict=True):
            L = labels(t, half, fps)
            assert len(L) == len(e), (t.take, len(L), len(e))
            lab += list(L.values())
            per_track.append(np.array([x["abrupt"] for x in L.values()], bool))
        mask = {k: np.array([x[k] for x in lab]) for k in ("rail", "vertical", "contact", "abrupt")}
        mask["free"] = ~mask["contact"] & ~mask["abrupt"]
        print(f"\n{obj} (test day {cfg['days']['test']}, {len(tracks)} tracks, {len(lab)} forecasts): "
              + ", ".join(f"{k} {m.mean() * 100:.0f} %" for k, m in mask.items()))
        rows = {}
        for name, r in rep["rows"].items():
            err = np.concatenate([np.asarray(x) for x in r["errors"]]) * 1e3
            tot = (err ** 2).sum()
            rows[name] = {k: {"n": int(m.sum()), "p50_mm": float(np.median(err[m])) if m.any() else None,
                              "p90_mm": float(np.quantile(err[m], 0.9)) if m.any() else None,
                              "share_sq_err": float((err[m] ** 2).sum() / tot)} for k, m in mask.items()}
            print(f"  {name:>42s}: " + "  ".join(
                f"{k} p50 {v['p50_mm']:5.1f} p90 {v['p90_mm']:5.1f}" for k, v in rows[name].items()
                if k in ("free", "contact", "abrupt")))
        ref = [np.asarray(x) for x in rep["rows"]["v3"]["errors"]]
        for name, r in rep["rows"].items():
            if name == "v3":
                continue
            e = [np.asarray(x) for x in r["errors"]]
            for k, sel in (("abrupt", lambda m: m), ("not abrupt", lambda m: ~m)):
                ci = paired_bootstrap([a[sel(m)] for a, m in zip(ref, per_track)],
                                      [b[sel(m)] for b, m in zip(e, per_track)])
                rows[name][f"vs_v3_{k}"] = ci
            print(f"  {name:>42s} vs v3, p50 difference: abrupt {np.round(rows[name]['vs_v3_abrupt']['p50_diff_ci_mm'], 1)}"
                  f"  not abrupt {np.round(rows[name]['vs_v3_not abrupt']['p50_diff_ci_mm'], 1)}")
        report[obj] = {"fractions": {k: float(m.mean()) for k, m in mask.items()}, "rows": rows}
    out = OUT / "results" / "contact_error_split.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
