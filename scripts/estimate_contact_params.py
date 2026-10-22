"""Restitution and rolling resistance estimated directly from the real training takes (never the test
takes): rail bounces (the ratio of lateral speed after and before a contact within 15 mm of a plausibly
measured rail) and relaxations of the speed relative to the belt (its deceleration over g). The objects
are irregular plastic balls. Used for E2c on the real recordings (papers/self-training-physical-ai).

    python scripts/estimate_contact_params.py TAKES_DIR
"""
import sys
from pathlib import Path

import numpy as np

from lrn.take import Take
from lrn.tracklets import extract, split

root = Path(sys.argv[1])
names = sorted(d.name for d in root.iterdir() if (d / "index.json").exists())
train, _ = split(names)
VB = 0.165
bounces, relax = [], []
for n in train:
    tk = Take(root / n)
    half = tk.belt_half if tk.rails else None
    for t in extract(tk, n):
        f, z = t.frames, t.z.astype(float)
        ff = np.arange(f[0], f[-1] + 1)
        zi = np.stack([np.interp(ff, f, z[:, a]) for a in range(3)], 1)
        dt = 1 / tk.fps
        r = float(np.mean(t.extent))
        # rail bounces: lateral velocity reverses; linear fits over 5 frames before and after
        y = zi[:, 1]
        for k in range(6, len(y) - 6):
            vin = np.polyfit(np.arange(5) * dt, y[k - 5:k], 1)[0]
            vout = np.polyfit(np.arange(5) * dt, y[k + 1:k + 6], 1)[0]
            gap = (half - abs(y[k]) - r) if half else None
            if half and half > 0.08 and vin * vout < 0 and abs(vin) > 0.08 and abs(gap) < 0.015:
                if (not bounces or bounces[-1][:2] != (n, int(ff[k]))
                        and (not bounces or abs(bounces[-1][1] - ff[k]) > 6)):
                    bounces.append((n, int(ff[k]), vin, vout, abs(vout / vin), gap))
        # relaxation toward the belt: forward speed above or below the belt, then approaching it
        x = zi[:, 0]
        v = np.gradient(x, dt)
        vs = np.convolve(v, np.ones(5) / 5, mode="same")
        rel = vs - VB
        for k in range(3, len(rel) - 12):
            if (abs(rel[k]) > 0.15 and np.sign(rel[k]) == np.sign(rel[k + 9])
                    and abs(rel[k + 9]) < abs(rel[k])):
                a = (abs(rel[k]) - abs(rel[k + 9])) / (9 * dt)
                relax.append((n, int(ff[k]), rel[k], a))
                break
b = np.array([x[4] for x in bounces])
print(f"rail bounces: {len(bounces)}; e = |v_out / v_in|: median {np.median(b):.2f}, quartiles "
      f"{np.quantile(b, 0.25):.2f} {np.quantile(b, 0.75):.2f}")
for x in bounces[:12]:
    gap = x[5] if x[5] is None else round(x[5] * 1e3, 1)
    print(f"  {x[0]} f{x[1]} vin {x[2]:+.2f} vout {x[3]:+.2f} e {x[4]:.2f} gap {gap} mm")
a = np.array([x[3] for x in relax])
print(f"relaxations toward the belt: {len(relax)}; deceleration of the relative speed (m/s^2): "
      f"median {np.median(a):.2f}, quartiles {np.quantile(a, 0.25):.2f} {np.quantile(a, 0.75):.2f}; "
      f"/ g: median {np.median(a) / 9.81:.3f}")
