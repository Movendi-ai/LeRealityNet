"""The rig's contact parameters from the drop and tilt tests (docs/rig_measurement_protocol.md).

    python scripts/rig_params.py rig_measurements/

Reads whichever of the filled templates (docs/rig_templates/) are present and prints, for each
parameter, the median, the quartiles and the per-ball medians (the balls are irregular; their spread is
part of the result), then the line that gives the physics-given model these values. The model reads one
restitution for every contact; the rail value is used, as rail contacts are the common case on this rig.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path


def rows(folder: Path, name: str) -> list[dict]:
    p = folder / name
    if not p.exists():
        return []
    with p.open() as f:
        return [r for r in csv.DictReader(f) if any(v.strip() for v in r.values())]


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def describe(values: list[float], by_ball: dict[str, list[float]] | None = None) -> str:
    if not values:
        return "no data"
    out = (f"median {quantile(values, 0.5):.3f} (quartiles {quantile(values, 0.25):.3f}-"
           f"{quantile(values, 0.75):.3f}, n {len(values)})")
    if by_ball:
        out += "; per ball " + ", ".join(f"{b} {quantile(v, 0.5):.3f}" for b, v in sorted(by_ball.items()))
    return out


def grouped(rs: list[dict], value) -> tuple[list[float], dict[str, list[float]]]:
    vals, by = [], {}
    for r in rs:
        v = value(r)
        if v is None:
            continue
        vals.append(v)
        by.setdefault(r.get("ball", "?"), []).append(v)
    return vals, by


def estimate(folder: Path) -> dict:
    """-> {parameter: (median, text)} for the parameters with data."""
    out = {}
    belt = [float(r["distance_m"]) / float(r["time_s"]) for r in rows(folder, "belt_speed.csv")]
    if belt:
        out["vb"] = (quantile(belt, 0.5), describe(belt))
    drops = rows(folder, "drops.csv")
    for h in sorted({float(r["drop_m"]) for r in drops}):
        v, by = grouped([r for r in drops if float(r["drop_m"]) == h],
                        lambda r: math.sqrt(max(float(r["rebound_m"]), 0.0) / float(r["drop_m"])))
        out[f"e_belt_{h:g}m"] = (quantile(v, 0.5), describe(v, by))
    v, by = grouped(rows(folder, "rail_impacts.csv"),
                    lambda r: abs(float(r["speed_out_mps"])) / abs(float(r["speed_in_mps"])))
    if v:
        out["e"] = (quantile(v, 0.5), describe(v, by))
    v, by = grouped(rows(folder, "tilt_rolling.csv"), lambda r: math.tan(math.radians(float(r["angle_deg"]))))
    if v:
        out["crr"] = (quantile(v, 0.5), describe(v, by))
    sl = rows(folder, "tilt_sliding.csv")
    v, by = grouped(sl, lambda r: math.tan(math.radians(float(r["angle_slide_deg"]))))
    if v:
        out["mu"] = (quantile(v, 0.5), describe(v, by))
    v, by = grouped(sl, lambda r: math.tan(math.radians(float(r["angle_start_deg"]))))
    if v:
        out["mu_static"] = (quantile(v, 0.5), describe(v, by))
    return out


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "rig_measurements")
    est = estimate(folder)
    names = {"vb": "belt speed (m/s)", "e": "restitution against a rail", "crr": "rolling resistance",
             "mu": "sliding friction", "mu_static": "static friction (not used by the model)"}
    for k, (_, text) in est.items():
        label = names.get(k) or f"restitution on the belt, dropped from {k.removeprefix('e_belt_')}"
        print(f"{label}: {text}")
    given = ["g=9.81"] + [f"{k}={est[k][0]:.3f}" for k in ("vb", "mu", "e", "crr") if k in est]
    print("\nfor the physics-given model:\n  python -m lrn.e2c_real TAKES --set " + " ".join(given)
          + " --no-identify")


if __name__ == "__main__":
    main()
