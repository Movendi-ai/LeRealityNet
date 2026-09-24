# LeRealityNet

A miniature reality model, predictive network only.

A reality model keeps a persistent estimate of the physical world and updates it from sensor data
in a loop: it predicts where things should be, compares that with the new observation, and
corrects. LeRealityNet isolates the first half of that loop. It is a small learned **process
model**: from a body's recent (noisy) positions and the geometry around it, it predicts the body's
acceleration for the next frame, together with a per-axis uncertainty. That (acceleration, sigma)
pair is exactly the control input and process noise Q of a Kalman filter's predict step, so a
trained model can replace a hand-written motion model in a tracker.

Everything is small on purpose. A built-in simulator provides exact ground truth, one model trains
in under ten minutes on a laptop CPU, and no external dataset is needed.

- `lrn/sim.py`: the world. Small boxes (2-8 cm per side) dropped, thrown or resting on a belt (z = 0, moving at vb along x)
  that ends at x_end in a drop to a floor. Per trajectory, hidden: g in 1..25 m/s^2, belt speed,
  restitution, friction. 240 Hz integration, 60 Hz frames, translation only, one body per trajectory.
- `lrn/predict.py`: the one rollout every predictor goes through (p' = p + v dt + a dt^2/2), the
  features (history, support profile, height above support, extent), the baselines `cv` and
  `bal_g` (ballistic with the TRUE g), the Gaussian NLL.
- `lrn/model.py`: DynamicsNet, an MLP over the last 32 positions and the local geometry: per frame
  (a, sigma_a), plus a start-state estimate (dp, sigma_p, dv, sigma_v); sigma_a is the Q.
- `lrn/data.py`: episodes kept whole on the device, windows gathered per batch; regimes.
- `lrn/train.py`: NLL over a 30-frame (0.5 s) rollout, AdamW + cosine; selection on val h = 8 and h = 30.
- `lrn/gate.py`: the gate. It writes `out/gate.json` and `docs/results.md` (generated, do not edit).
- `lrn/view.py`: the viewer (Rerun): truth vs every predictor's rollout, scrubbable per frame.

Deliberately kept out (for now): rotation, multiple touching bodies, occlusion, a voxel window of
the scene, tracker-style velocity errors, surprise detection. See `docs/design.md` for the order.

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -e ".[test,viz]"                           # viz = Rerun, for the viewer only
```

## Run

```bash
pytest -q                                   # 9 tests, ~10 s
python -m lrn.train --seed 0                # ~8 min on a laptop CPU -> out/models/learned_s0.pt
python -m lrn.train --seed 0 --g-given      # the ceiling row
python -m lrn.gate                          # -> out/gate.json, docs/results.md
```

CPU is the default for training: on this MLP it measured 11 ms/step, against 17 on MPS (23 Sep 2026).

## View

The viewer uses [Rerun](https://rerun.io) (MIT / Apache-2.0).

```bash
python -m lrn.view                          # opens the Rerun viewer on 4 showcase test trajectories
python -m lrn.view --save out/showcase.rrd  # or write a recording; open it later with: rerun out/showcase.rrd
python -m lrn.view --traj 3 17 42 --models out/models/learned_s1.pt --sigma30
```

What it shows, per trajectory (slots are side by side along +y):
- the belt (with an arrow for its speed), its end face, and the floor past the drop;
- the body's truth box (solid, tan), labelled with its regime (free / landing / bounce / belt / rest);
- the noisy observations the predictors see (yellow);
- the truth path ahead (grey);
- each predictor's 0.5 s rollout from the current frame: cv blue, bal_g orange, learned green,
  learned_g purple;
- the learned 1-sigma ellipsoid at h = 8 (plus h = 30 with `--sigma30`).

The side panel plots every predictor's h = 8 error over the frames, and the table lists each
trajectory's hidden parameters. Scrub the `frame` timeline at the bottom. A recording can also be served to a browser with
`rerun --serve-web out/showcase.rrd`.

## License

MIT, see [LICENSE](LICENSE).
