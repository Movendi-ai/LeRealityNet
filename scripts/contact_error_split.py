"""Where the real-take forecast errors are: 0.5 s forecasts whose window holds a contact, against those
in free motion. Reuses E4's saved errors (out/results/e4_<object>.json, the test day), no new runs.

    python scripts/contact_error_split.py ~/dev/Movendi/conveyor-takes-sep

Each forecast starts at an observed frame f and is scored at f + 15 (0.5 s at 30 fps). Its window (the labels: lrn.e5.labels)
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
from lrn.e5 import labels
from lrn.model import OUT
from lrn.tracklets import paired_bootstrap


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
