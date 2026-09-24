# LeRealityNet

**A minimal, reproducible testbed for reality models: learned physical prediction inside a persistent
predict-observe-compare-correct loop, small enough to train, test and take apart on a laptop.**

![0.5 s predictions on a held-out trajectory](docs/img/hero.gif)

*One held-out trajectory, seen from the side (LeRealityNet v1.1). From its last 32 noisy observations, each model
predicts the next 0.5 s (dots: path end). The box is coming down from a bounce. The quadratic fit
and constant velocity send it through the belt. LeRealityNet lands it on the belt inside its 1-sigma
ellipse (dashed), although it was never told the gravity (13.1 m/s² here).*

## What this is

A **reality model** keeps a persistent estimate of the physical world and runs one loop, every frame:

- **predict** where things should be;
- **observe** (when it can see);
- **compare** the two;
- **correct** its estimate.

When a thing is hidden, the prediction carries it. When an observation cannot be explained, that
is a surprise.

LeRealityNet is a testbed for that loop at the smallest size where it is still interesting. It is
not a full reality model: the state, the measurement model and the association are hand-specified,
and only the dynamics are learned (see Limits). It is built for the first experiments, persistence
and prediction-informed association, with exact ground truth and honest baselines:

- **The world.** Small boxes fall, bounce, ride a moving belt and drop off its end. Every trajectory
  has its own hidden gravity (1-25 m/s²), belt speed, restitution and friction.
- **The model.** A 35 k-parameter network is the loop's process model. From 32 noisy positions and
  the geometry around the body, it predicts the next acceleration and how unsure it is. That output
  is exactly the control input and process noise of a Kalman filter.
- **The loop.** The network runs inside that filter, and is trained inside it, through occlusions.
- **The benchmark.** Five questions a reality model must answer, with fixed seeds, runnable baselines
  and a one-line API for your own model: [docs/benchmark.md](docs/benchmark.md).

Everything runs on a CPU: about 20 minutes to train, and under a minute for each benchmark. The
world is simulated, so the ground truth is exact and nothing needs downloading.

## Results (v1.1, 3 seeds, held-out test sets)

**Where will it be?** Median position error over 100,000 test windows. Every baseline starts from
a least-squares fit whose length was chosen on validation (`python -m lrn.baselines`).
[Full tables, by regime, with bootstrap intervals and proper scoring](docs/results.md).

| process model | all, 0.133 s | all, 0.5 s | free flight, 0.5 s | landing, 0.5 s | bounce, 0.5 s |
|---|---|---|---|---|---|
| constant velocity | 2.6 mm | 7.1 mm | 406 mm | 291 mm | 264 mm |
| ballistic, **given the true gravity** | 2.4 mm | 6.4 mm | **5.1 mm** | 731 mm | 109 mm |
| quadratic fit (gravity estimated from 32 frames) | 4.0 mm | 44.5 mm | 14.4 mm | 722 mm | 309 mm |
| **LeRealityNet v1.1** (never given gravity) | **1.2 mm** | **2.6-2.8 mm** | 21-24 mm | **33-35 mm** | **41-43 mm** |

Each analytic model wins where its assumption holds. In pure free flight, a parabola through 32
frames still beats the network, and the ballistic model given the true gravity beats everything.
LeRealityNet is the only model that holds across regimes:
- landings: about 8x better than the best baseline;
- bounces: about 2.5x better;
- on the belt and at rest: about 3x better.

v1.1 learns a correction on top of that same parabola. That cut its own free-flight error from 38
to 22 mm (v1 had 35-40), without losing any other regime.

**Is it still there, and is it the same one?** The body is hidden for a while, and a look-alike
appears 2-20 cm away when it comes back. [Full tables](docs/results_loop.md).

| process model in the same Kalman filter | identity kept after 0.1 / 0.25 / 0.5 / 1 s hidden | error at reappearance after 1 s |
|---|---|---|
| constant velocity | 0.92 / 0.84 / 0.75 / 0.62 | 188 mm |
| ballistic, given the true gravity | 0.93 / 0.84 / 0.73 / 0.59 | 195 mm |
| quadratic fit | 0.90 / 0.79 / 0.63 / 0.50 | 485 mm |
| **LeRealityNet v1.1** | **1.00 / 1.00 / 0.98-0.99 / 0.96** | **8-10 mm** |

**Did something impossible happen?** Half the test trajectories get one unphysical push. A model
that knows physics should flag the push and not the landings.

| process model | AUROC, pushes vs landings | at the threshold that catches 95 % of pushes: landings flagged |
|---|---|---|
| constant velocity | 0.28 | 87 % |
| quadratic fit | 0.28 | 87 % |
| **LeRealityNet v1.1** | **0.996** | **1.4-2.1 %** |

**Several bodies, unlabeled observations.** Four bodies per scene. Each is hidden at random, and the
sensor never says which observation is which. [Full table](docs/results_multi.md).

| process model | associations correct | identity swaps | tracks holding their own body at its last sighting |
|---|---|---|---|
| constant velocity | 57.9 % | 6.4 % | 40 % |
| **LeRealityNet v1.1** | **93.6-94.6 %** | **0.5-0.8 %** | **91-93 %** |

![Identity through occlusion, seen from above](docs/img/multi.gif)

*One test scene from above, with four bodies on the belt. A body is hollow while hidden. Each track
is a ring in the color of the body it should follow, with a dot in the color of the body whose
observation it currently holds. On the left, constant velocity loses track and swaps identities
(rings and dots disagree). On the right, LeRealityNet keeps every body.*

Filtering with every frame observed: 0.79-0.94 mm median error, against 2.0 mm for the raw
observations and 1.82 mm with constant velocity.

### Hypotheses H1 and H2 of the reality-model position paper

LeRealityNet tests the first two falsifiable hypotheses of the reality-model position paper
(L. H. Leroy, *Reality Models Must Discover Their Own Dimensions*, in preparation), section 6. Numbers are for v1.1 over 3 seeds; [full tables](docs/results_hypotheses.md).

**H1: persistence improves prediction when observations are missing.** Same model, same filter,
and a body hidden for 0.5 s. Three conditions:
- **persist:** keep predicting through the gap;
- **truncate:** hold the last estimate;
- **reset:** rebuild the state from new observations.

| after a 0.5 s gap | state error, next 10 frames | NLL per observation | 0.5 s forecast from 5 frames after | identity at reappearance |
|---|---|---|---|---|
| persist | **1.1-1.3 mm** | **-14.1 to -14.3** | **5.5-7.2 mm** | **0.98-0.99** |
| truncate | 1.9 mm | -11.2 to -11.5 | 353-443 mm | 0.58-0.76 |
| reset | 1.6-1.7 mm | -12.8 to -13.3 | 25-33 mm | n/a |

Supported, with one nuance: for constant velocity, persistence brings no state benefit
(1.88-1.90 mm in all three conditions). Persistence pays when there is a dynamics model worth
persisting.

**H2: predictive attribution improves continuity.** Several bodies, unlabeled observations.
Association by the predicted state, against the same association by each track's last position:

| association | ordinary scenes: correct / swaps | scenes with unexpected pushes: correct / swaps |
|---|---|---|
| LeRealityNet, predicted | **93.6-94.6 % / 0.5-0.8 %** | **70.1-71.2 % / 1.2-2.1 %** |
| LeRealityNet, last position | 25.5-29.8 % / 5.1-5.6 % | 21.3-25.1 % / 5.5-6.4 % |
| constant velocity, predicted | 57.9 % / 6.4 % | 54.7 % / 6.6 % |
| constant velocity, last position | 47.5 % / 9.0 % | 44.1 % / 8.5 % |

Supported. The draft's warned failure mode is also visible: under unexpected pushes the learned
model falls from about 94 % to about 71 % correct, while constant velocity barely moves. A
confident model is hurt more by the impossible, although it stays well ahead.

![Forecasting error by regime](docs/img/forecast.png)
![Identity through occlusion and surprise](docs/img/loop.png)

The gravity-given network (`learned_g`, 1 seed) is no better on the all-window medians or in free
flight than the one that infers gravity from 32 frames of memory. It is much better in bounces
(17 vs 41-43 mm at 0.5 s), where knowing g exactly still helps. [docs/design.md](docs/design.md) tells how each number was reached,
including the mistakes the harnesses caught.

## Quickstart

Requires Python 3.12 or newer (macOS ships 3.9: use `python3.12`, or [uv](https://docs.astral.sh/uv/)).

```bash
git clone https://github.com/Movendi-ai/LeRealityNet && cd LeRealityNet
python3.12 -m venv .venv && source .venv/bin/activate     # or: uv venv -p 3.12 && source .venv/bin/activate
pip install -e ".[test,viz]"          # numpy + torch; viz adds the Rerun viewer
pytest -q                             # 17 tests, ~15 s
```

On Linux without a GPU, install the CPU build of torch first (a much smaller download):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

**See it.** The shipped checkpoints in `checkpoints/` are used when you have not trained your own.

```bash
python -m lrn.view                    # 4 trajectories: truth vs every model's 0.5 s rollout
python -m lrn.view --multi            # several bodies: identity kept (or swapped) through occlusion
python -m lrn.view --save out/showcase.rrd   # or write a recording, open later with: rerun out/showcase.rrd
```

The viewer is [Rerun](https://rerun.io) (MIT / Apache-2.0). Drag the `frame` timeline at the bottom
to scrub, or press play.

**Train it.**

```bash
python -m lrn.train --seed 0          # ~20 min on a laptop CPU -> out/models/learned_s0.pt
python -m lrn.train --seed 0 --g-given   # the ceiling: gravity handed to the network
```

**Benchmark it.** Each harness prints its table and writes a json and a markdown table to
`out/results/`, which is yours and untracked. It scores the baselines plus your models in
`out/models/`, or the shipped checkpoints if you have none, and prints which models it used. Each
takes under a minute.

```bash
python -m lrn.gate                    # forecasting
python -m lrn.loop                    # persistence, identity, surprise, filtering (tunes the noise scales)
python -m lrn.multi                   # several bodies (after lrn.loop: it uses those tuned scales)
pip install -e ".[plots]" && python scripts/make_figures.py   # the figures, into out/img/
```

`--publish` writes the tracked `results/*.json` and `docs/results*.md` (and, for the figures,
`docs/img/`) instead. Use it only when you submit a result.

## Benchmark your own model

A process model is any object with a `name` and an `accel` method:

```python
import torch
from lrn.bench import forecast, loop_suite

class MyModel:
    name = "my_model"
    def accel(self, hist, v, scene):
        # hist:  (B, 32, 3) positions in m, oldest first: observed, then its own predictions
        # v:     (B, 3) the current velocity in m/s
        # scene: (B, 9) columns 0-4 are visible geometry: x_end (where the belt ends), z_floor,
        #        hx, hy, hz (box half-extents). Columns 5-8 are the hidden physics g, vb, e, mu:
        #        reading them is cheating (see docs/benchmark.md).
        a = torch.zeros_like(v)           # total acceleration in m/s^2, gravity included
        return a, None                    # (B, 3), and its per-axis std, or None

print(forecast(MyModel())["h30"]["all"])  # zeros = constant velocity from a 4-frame velocity
print(loop_suite(MyModel())["persistence"]["60"]["all"])
```

To correct the start of the open-loop rollout as well, add
`init_state(hist, scene) -> (dp, sigma_p, dv, sigma_v)`, as the baselines in `lrn/predict.py` do.

[examples/custom_predictor.py](examples/custom_predictor.py) is a complete hand-engineered physics
model, scored in about 2 seconds on a reduced test set. Use the defaults of `forecast(pred)` and
`loop_suite(pred)` for numbers comparable with the tables above. The rules (splits, seeds, what counts as cheating, how to report)
are in [docs/benchmark.md](docs/benchmark.md).

## Glossary

- **h = 8 / h = 30.** 8 and 30 frames ahead at 60 Hz: 0.133 s and 0.5 s.
- **Regimes**, defined from the truth over the scored horizon:
  - **free:** airborne throughout;
  - **landing:** airborne now, touching down within the horizon;
  - **bounce:** on a support now, airborne later;
  - **belt:** on a support throughout, moving;
  - **rest:** on a support throughout, under 2 cm/s.
- **NIS.** The normalised innovation squared: how far an observation falls from the prediction,
  in units of the predicted uncertainty. It is the loop's surprise score.
- **Gaps K = 6, 15, 30, 60.** Frames hidden: 0.1, 0.25, 0.5 and 1 s.
- **Identity kept.** The body reappears inside the model's 99 % gate, and closer in likelihood
  than a look-alike 2-20 cm away.
- **sigma_a / q_scale.** The one noise number each process model gets in the Kalman filter, tuned
  on validation: an acceleration std for the baselines, a scale on the network's own sigma for
  LeRealityNet.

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
| [`lrn/model.py`](lrn/model.py) | DynamicsNet: an MLP over 32 positions, their quadratic fits and the local support geometry. It outputs a correction to the fit's acceleration and a sigma, plus a start-state estimate |
| [`lrn/latent.py`](lrn/latent.py) | LatentNet (experimental): a persistent 64-float recurrent state per body in place of the 32-frame window |
| [`lrn/hypotheses.py`](lrn/hypotheses.py) | the position paper's H1 (persistence) and H2 (predictive attribution) |
| [`lrn/loop.py`](lrn/loop.py) | the reality-model loop (a batched Kalman filter with a pluggable process model), its in-loop training loss, and the persistence, identity, surprise and filtering benchmarks |
| [`lrn/multi.py`](lrn/multi.py) | several bodies with unlabeled observations: gated association, identity metrics |
| [`lrn/train.py`](lrn/train.py) | training: open-loop NLL over 0.5 s plus the in-loop NLL through random occlusions |
| [`lrn/gate.py`](lrn/gate.py), [`lrn/bench.py`](lrn/bench.py) | the forecasting benchmark and the public benchmarking API |
| [`lrn/baselines.py`](lrn/baselines.py) | chooses each baseline's fit length on validation |
| [`lrn/view.py`](lrn/view.py) | the Rerun viewer |

Three things made the difference, each measured along the way ([docs/design.md](docs/design.md);
the numbers in this list are from the intermediate single-seed models, before in-loop training):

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

## Limits (v0 world, v1.1 model)

- **Hand-specified structure.** Per body, the state is position, velocity and their covariance,
  plus a 32-frame window the network re-reads each step, not a compact learned latent. The support
  space is 3-D space, the measurement model is given, and association is hard and greedy on NIS.
  Only the dynamics (acceleration and its uncertainty) are learned.
- **Scope.** Translation only: no rotation. Bodies do not collide with each other. Observations are
  box centres, not point clouds.
- **Free flight.** Even with its residual on the quadratic fit, the network is 1.6x worse than the
  fit alone in pure free flight (21-24 vs 14 mm at 0.5 s). Its correction hurts where none is needed.
- **Bounces** remain hard (restitution is hidden): 41-43 mm at 0.5 s, against 17 mm when gravity is given.
- **Uncertainty is conservative** open-loop (1-sigma coverage 0.79 overall at 0.133 s and 0.95 at 0.5 s, against 0.683). In the loop,
  one noise scale is tuned per model.
- **Simulated world.** The point is a clean, exact testbed for ideas that then have to survive real
  sensors.

Well-posed research questions, each with the number to beat and the harness that measures it, are
in [docs/open_problems.md](docs/open_problems.md). Planned next: closing the free-flight gap, rotation, collisions, track birth and death, point-cloud observations with model
points, and a learned correlation for calibrated long-horizon uncertainty. Contributions are welcome:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Citing

If LeRealityNet is useful in your work, please cite it. GitHub's "Cite this repository" button uses
[CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
