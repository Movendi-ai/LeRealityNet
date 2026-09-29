"""Select the clean single-object takes of each kind from the survey of the shared store.

    python scripts/select_takes.py SURVEY.jsonl OUT_DIR      # -> OUT_DIR/egg_takes.txt, ball_takes.txt

The survey (one JSON line per take: frames, object frames, the object's median colour and extent at its
best frame, its travel) was made on the store without copying the takes. No take carries a label of what
it shows, so the kind is read from the data:

- eggs: tan brown (hue below 0.12 or above 0.9), horizontal extent at most 8 cm; later checked to be
  smaller than the balls and elongated (median 5.2 x 4.1 cm, principal-axis ratio 1.32, against 8.2 x 6.9
  cm and 1.18 for the balls measured the same way; the 23 Sep objects are larger, 6.9 x 4.9 cm, than the
  16 Sep ones, 5.0 x 3.9 cm);
- balls: green (hue 0.17-0.45), horizontal extent at most 11 cm (the irregular plastic balls, about 7.5
  cm); the 25 Sep takes are left out (they hold several balls and hands, and are used elsewhere).

Both: at least 90 frames with the object, at least 0.2 m of travel along the belt. E4 splits them by day
(lrn/e4.py).
"""
from __future__ import annotations

import colorsys
import json
import sys
from pathlib import Path


def hue(r: dict) -> float:
    return colorsys.rgb_to_hsv(*[c / 255 for c in r["rgb_median"]])[0]


def clean(r: dict, max_extent_cm: float) -> bool:
    e = r.get("extent_cm")
    return (r.get("object_frames", 0) >= 90 and bool(e) and max(e[:2]) <= max_extent_cm
            and abs(r.get("travel_x_m", 0.0)) >= 0.2 and bool(r.get("rgb_median")))


def select(rows: list[dict]) -> dict[str, list[str]]:
    eggs = [r["take"] for r in rows if clean(r, 8.0) and (hue(r) < 0.12 or hue(r) > 0.9)]
    balls = [r["take"] for r in rows if clean(r, 11.0) and 0.17 < hue(r) < 0.45
             and r["take"].startswith("rec-202609") and not r["take"].startswith("rec-20260925")]
    return {"egg_takes.txt": sorted(eggs), "ball_takes.txt": sorted(balls)}


def main() -> None:
    survey, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in survey.read_text().splitlines() if line.strip()]
    out.mkdir(parents=True, exist_ok=True)
    for name, takes in select(rows).items():
        (out / name).write_text("\n".join(takes))
        days: dict[str, int] = {}
        for t in takes:
            days[t[4:12]] = days.get(t[4:12], 0) + 1
        print(f"{name}: {len(takes)} takes {days}")


if __name__ == "__main__":
    main()
