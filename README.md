# LeRealityNet

**A tiny reality model: learned physical prediction that you can train, test and take apart on a laptop.**

![0.5 s predictions on a held-out trajectory](docs/img/hero.gif)

*One held-out trajectory, seen from the side. From its last 32 noisy observations, each model
predicts the next 0.5 s (dots: path end). The box has just bounced. The quadratic fit launches it
upward and constant velocity sends it sideways. LeRealityNet lands it on the belt inside its 1-sigma
ellipse (dashed), although it was never told the gravity (13.1 m/s² here).*

## What this is

A **reality model** keeps a persistent estimate of the physical world and runs one loop, every frame:

- **predict** where things should be;
- **observe** (when it can see);
- **compare** the two;
- **correct** its estimate.

When a thing is hidden, the prediction carries it. When an observation cannot be explained, that
is a surprise.

LeRealityNet is that loop at the smallest size where it is still interesting:

- **The world.** Small boxes fall, bounce, ride a moving belt and drop off its end. Every trajectory
  has its own hidden gravity (1-25 m/s²), belt speed, restitution and friction.
- **The model.** A 32 k-parameter network is the loop's process model. From 32 noisy positions and
  the geometry around the body, it predicts the next acceleration and how unsure it is. That output
  is exactly the control input and process noise of a Kalman filter.
- **The loop.** The network runs inside that filter, and is trained inside it, through occlusions.
- **The benchmark.** Four questions a reality model must answer, with fixed seeds, runnable baselines
  and a one-line API for your own model: [docs/benchmark.md](docs/benchmark.md).

Everything runs on a CPU: about 20 minutes to train, and a few minutes for every benchmark. The
world is simulated, so the ground truth is exact and nothing needs downloading.

## Results (v1, 3 seeds, held-out test sets)

**Where will it be?** Median position error over 100,000 test windows. [Full tables, by regime](docs/results.md).

| process model | 0.133 s ahead | 0.5 s ahead | 0.5 s ahead, free flight | 0.5 s ahead, landing |
|---|---|---|---|---|
| constant velocity | 11.2 mm | 40.1 mm | 294 mm | 296 mm |
| ballistic, **given the true gravity** | 10.7 mm | 37.0 mm | 42 mm | 451 mm |
| quadratic fit (gravity estimated on the fly) | 7.9 mm | 56.0 mm | 47 mm | 1028 mm |
| **LeRealityNet** (never given gravity) | **1.3 mm** | **3.0 mm** | **35-40 mm** | **38-40 mm** |

**Is it still there, and is it the same one?** The body is hidden for a while, and a look-alike
appears 2-20 cm away when it comes back. [Full tables](docs/results_loop.md).

| process model in the same Kalman filter | identity kept after 0.1 / 0.25 / 0.5 / 1 s hidden | error at reappearance after 1 s |
|---|---|---|
| constant velocity | 0.92 / 0.84 / 0.75 / 0.62 | 188 mm |
| quadratic fit | 0.89 / 0.72 / 0.56 / 0.46 | 726 mm |
| **LeRealityNet** | **1.00 / 0.99 / 0.98 / 0.95-0.96** | **10-11 mm** |

**Did something impossible happen?** Half the test trajectories get one unphysical push. A model
that knows physics should flag the push and not the landings.

| process model | AUROC, pushes vs landings | at the threshold that catches 95 % of pushes: landings flagged |
|---|---|---|
| constant velocity | 0.28 | 86 % |
| quadratic fit | 0.27 | 86 % |
| **LeRealityNet** | **0.995** | **1.2-2.1 %** |

**Several bodies, unlabeled observations.** Four bodies per scene. Each is hidden at random, and the
sensor never says which observation is which. [Full table](docs/results_multi.md).

| process model | associations correct | identity swaps | tracks still owning their body at the end |
|---|---|---|---|
| constant velocity | 57.9 % | 6.4 % | 50 % |
| **LeRealityNet** | **94.4 %** | **0.4-0.5 %** | **96 %** |

Filtering with every frame observed: 0.78-0.79 mm median error, against 2.0 mm for the raw
observations and 1.82 mm with constant velocity.

![Forecasting error by regime](docs/img/forecast.png)
![Identity through occlusion and surprise](docs/img/loop.png)

The gravity-given ceiling (`learned_g`) is no better overall than the model that infers gravity
from 32 frames of memory. [docs/design.md](docs/design.md) tells how each number was reached,
including the mistakes the harnesses caught.

## Quickstart

```bash
git clone https://github.com/Movendi-ai/LeRealityNet && cd LeRealityNet
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test,viz]"          # numpy + torch; viz adds the Rerun viewer
pytest -q                             # 14 tests, ~10 s
```

**See it.** The shipped checkpoints in `checkpoints/` are used when you have not trained your own.

```bash
python -m lrn.view                    # 4 trajectories: truth vs every model's 0.5 s rollout
python -m lrn.view --multi            # several bodies: identity kept (or swapped) through occlusion
python -m lrn.view --save out/showcase.rrd   # or write a recording, open later with: rerun out/showcase.rrd
```

The viewer is [Rerun](https://rerun.io) (MIT / Apache-2.0). Scrub the `frame` timeline at the bottom.

**Train it.**

```bash
python -m lrn.train --seed 0          # ~20 min on a laptop CPU -> out/models/learned_s0.pt
python -m lrn.train --seed 0 --g-given   # the ceiling: gravity handed to the network
```

**Benchmark it.** Each command writes `out/*.json` plus a generated table in `docs/`.

```bash
python -m lrn.gate                    # forecasting -> docs/results.md
python -m lrn.loop                    # persistence, identity, surprise, filtering -> docs/results_loop.md
python -m lrn.multi                   # several bodies -> docs/results_multi.md
pip install -e ".[plots]" && python scripts/make_figures.py   # the figures above
```

## Benchmark your own model

A process model is any object with a `name` and an `accel` method:

```python
from lrn.bench import forecast, loop_suite

class MyModel:
    name = "my_model"
    def accel(self, hist, v, scene):
        # hist:  (B, 32, 3) positions, observed and then its own predictions
        # v:     (B, 3) the current velocity
        # scene: (B, 9) geometry: x_end, z_floor, hx, hy, hz (the other columns are hidden physics)
        return a, sigma                   # (B, 3) acceleration, (B, 3) its std or None

print(forecast(MyModel())["h30"]["all"])
print(loop_suite(MyModel())["surprise"])
```

[examples/custom_predictor.py](examples/custom_predictor.py) is a complete hand-engineered physics
model, scored in about 2 seconds. The rules (splits, seeds, what counts as cheating, how to report)
are in [docs/benchmark.md](docs/benchmark.md).

## How it works

```mermaid
flowchart LR
    O[observation<br/>or nothing] --> C{compare<br/>NIS = surprise}
    P[predict<br/>LeRealityNet: a, sigma_a] --> C
    C -->|seen| K[correct<br/>Kalman update]
    C -->|hidden| H[persist<br/>prediction stands]
    K --> S[(state per body<br/>p, v, P, 32-frame history)]
    H --> S
    S --> P
```

| file | what it holds |
|---|---|
| [`lrn/sim.py`](lrn/sim.py) | the world: 240 Hz integration, 60 Hz frames, belt, drop, floor, hidden physics, optional unphysical pushes, multi-body scenes |
| [`lrn/predict.py`](lrn/predict.py) | the one rollout every predictor goes through, the uncertainty algebra, the baselines (constant velocity, ballistic, quadratic fit) |
| [`lrn/model.py`](lrn/model.py) | DynamicsNet: an MLP over 32 positions and the local support geometry that outputs acceleration and sigma, plus a start-state estimate |
| [`lrn/loop.py`](lrn/loop.py) | the reality-model loop (a batched Kalman filter with a pluggable process model), its in-loop training loss, and the persistence, identity, surprise and filtering benchmarks |
| [`lrn/multi.py`](lrn/multi.py) | several bodies with unlabeled observations: gated association, identity metrics |
| [`lrn/train.py`](lrn/train.py) | training: open-loop NLL over 0.5 s plus the in-loop NLL through random occlusions |
| [`lrn/gate.py`](lrn/gate.py), [`lrn/bench.py`](lrn/bench.py) | the forecasting benchmark and the public benchmarking API |
| [`lrn/view.py`](lrn/view.py) | the Rerun viewer |

Three things made the difference, each measured ([docs/design.md](docs/design.md)):

1. **Memory is gravity.** With 8 frames of history, gravity can be estimated to about 0.7 m/s²,
   which costs about 90 mm at 0.5 s. With 32 frames the free-flight error drops from 85 to 24 mm.
   The network infers each trajectory's hidden gravity from its own past.
2. **Estimate the start, not only the future.** Learned corrections of the start position and
   velocity (noisy last observation, lagging finite-difference velocity) cut the short-horizon
   error from 2.0 to 1.2 mm.
3. **Train the process model inside the loop it will run in.** Trained open-loop only, the network
   was a poor filter: 2.9 mm, worse than the raw observations. The per-frame accelerations were not
   individually constrained. Trained through the same differentiable Kalman filter with random
   occlusions, it filters to 0.78-0.79 mm and keeps identity 95-96 % of the time after 1 s hidden.

## Limits (v0 world, v1 model)

- **Scope.** Translation only: no rotation. Bodies do not collide with each other. Observations are
  box centres, not point clouds.
- **Bounces** remain the hardest regime (restitution is hidden). 0.5 s errors are 42-45 mm there,
  against 20 mm when gravity is given.
- **Uncertainty is conservative** open-loop (1-sigma coverage 0.78 overall at 0.133 s). In the loop,
  one noise scale is tuned per model.
- **Simulated world.** The point is a clean, exact testbed for ideas that then have to survive real
  sensors.

Planned next: rotation, collisions, track birth and death, point-cloud observations with model
points, and a learned correlation for calibrated long-horizon uncertainty. Contributions are welcome:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

If LeRealityNet is useful in your work, please cite it. GitHub's "Cite this repository" button uses
[CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
