"""Benchmark any predictor in a few lines: the same test sets, seeds and metrics as the published tables.

    from lrn.bench import forecast, loop_suite
    rows = forecast(my_predictor)          # open-loop forecasting, by regime, h = 8 and h = 30
    loop = loop_suite(my_predictor)        # persistence, identity, surprise, filtering in the loop

A predictor is any object with `name` and `accel(hist, v, scene) -> (a, sigma_a or None)`:
hist (B, 32, 3) positions (observed, then its own predictions), v (B, 3) the current velocity,
scene (B, 11) the trajectory's scene row (use only the geometry: x_end, z_floor, hx, hy, hz, shape; the
columns g, vb, e, mu are the hidden physics and reading them is cheating, except for a declared
ceiling). Optionally `init_state(hist, scene) -> (dp, sigma_p, dv, sigma_v)` to correct the start.
See examples/custom_predictor.py.
"""
from __future__ import annotations

import torch

from . import sim
from .data import EpisodeSet
from .gate import evaluate
from .loop import GAPS, filtering, persistence, surprise, tune

TEST_SEED, TEST_NOISE = 2, 202
VAL_SEED, VAL_NOISE = 1, 101
PUSH_SEED, PUSH_NOISE = 4, 404
WINDOW_SEED = 2024


def forecast(pred, n_test: int = 2000, windows: int = 100000, world: str = "v0") -> dict:
    """Open-loop position error p50/p90 (mm) by regime at h = 8 and h = 30, and calibration."""
    es = EpisodeSet(sim.simulate(n_test, seed=TEST_SEED, world=world), torch.device("cpu"),
                    noise_seed=TEST_NOISE)
    traj, t = es.sample_index(windows, torch.Generator().manual_seed(WINDOW_SEED))
    return evaluate(pred, es, traj, t)


def loop_suite(pred, key: str | None = None, grid=None, n_test: int = 2000, n_val: int = 1000,
               world: str = "v0") -> dict:
    """Run the predictor as the process model of the Kalman loop. One noise scalar is tuned on the
    validation set (key "sigma_a" for predictors without a sigma, "q_scale" for those with one)."""
    with torch.no_grad():
        dev = torch.device("cpu")
        es_val = EpisodeSet(sim.simulate(n_val, seed=VAL_SEED, world=world), dev, noise_seed=VAL_NOISE)
        es = EpisodeSet(sim.simulate(n_test, seed=TEST_SEED, world=world), dev, noise_seed=TEST_NOISE)
        ep_k = sim.simulate(n_test, seed=PUSH_SEED, kick_frac=0.5, world=world)
        es_k = EpisodeSet(ep_k, dev, noise_seed=PUSH_NOISE)
        if key is None:
            if getattr(pred, "recurrent", False):
                key = "q_scale"
            else:
                probe = pred.accel(es.obs[:2, :32], torch.zeros(2, 3), es.scene[:2])[1]
                key = "sigma_a" if probe is None else "q_scale"
        if grid is None:
            grid = (0.3, 1, 3, 10, 30, 100) if key == "sigma_a" else (0.25, 0.5, 1, 2, 4, 8)
        best, scores = tune(pred, es_val, grid, key)
        kw = {"q_scale": best, "sigma_a": 1.0} if key == "q_scale" else {"q_scale": 1.0, "sigma_a": best}
        return {"tuned_key": key, "tuned": best, "tune_scores": {str(k): v for k, v in scores.items()},
                "persistence": {str(K): persistence(pred, es, K, **kw) for K in GAPS},
                "surprise": surprise(pred, es_k, torch.from_numpy(ep_k.kick_frame), **kw),
                "filtering": filtering(pred, es, **kw)}
