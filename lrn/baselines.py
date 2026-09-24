"""Choose each baseline's fit window on the validation set, the way the learned model's settings
were chosen: the geometric mean of the h = 8 and h = 30 position error p50.

    python -m lrn.baselines
"""
from __future__ import annotations

import math

import torch

from . import sim
from .data import EpisodeSet
from .gate import evaluate
from .predict import Ballistic, ConstantVelocity, QuadraticFit

WINDOWS = (4, 8, 16, 32)


def main() -> None:
    es = EpisodeSet(sim.simulate(2000, seed=1), torch.device("cpu"), noise_seed=101)
    traj, t = es.sample_index(50000, torch.Generator().manual_seed(7))
    for cls in (ConstantVelocity, Ballistic, QuadraticFit):
        scores = {}
        for n in WINDOWS:
            if cls is QuadraticFit and n < 8:
                continue
            m = evaluate(cls(n), es, traj, t)
            p8, p30 = m["h8"]["all"]["p50_mm"], m["h30"]["all"]["p50_mm"]
            scores[n] = math.sqrt(p8 * p30)
            print(f"{cls.__name__:>16s} n={n:2d}  h8 {p8:6.2f}  h30 {p30:6.2f}  score {scores[n]:6.2f}")
        print(f"{cls.__name__:>16s} best n = {min(scores, key=scores.get)}")


if __name__ == "__main__":
    main()
