# LeRealityNet design

## Scope

- **Target:** body dynamics. The network is a process model. At each frame it outputs an
  acceleration plus a per-axis sigma, which is the control input and process noise Q of a Kalman
  filter's predict step.
- **Data:** a built-in simulator (`lrn/sim.py`). Ground truth is exact, and the whole dataset fits in RAM.
- **Compute:** a laptop. One model trains in about 20 minutes on a CPU.

## The contract

- **Rollout:** every predictor (baselines and network) goes through one integrator,
  p' = p + v dt + a dt^2 / 2, v' = v + a dt. The start is the last observation and a 4-frame
  least-squares velocity. A predictor may correct that start with `init_state`.
- **Loss:** the Gaussian negative log-likelihood of the true positions over the whole 30-frame
  (0.5 s) rollout.
- **Uncertainty:** the position sigma at horizon h is sigma_p + sigma_v h dt + sum_k sigma_a,k
  dt^2 (h - k + 1/2), with every term treated as fully correlated. The acceleration sigma is the
  filter's Q (derivation in `lrn/predict.py`).
- **Inputs:** only what a 3-D map of the scene would show: the last 32 observed positions, the
  support profile under and around the body, and the body's extent.
- **Hidden:** gravity (1-25 m/s^2 per trajectory), belt speed, restitution, friction and contact
  are never inputs. The "g given" row is a ceiling and is never a candidate.

## How the model got here (each step measured by `lrn.gate`, 23 Sep 2026)

The intermediate rows are historical runs, seed 0 only, and their files are not shipped. The
baselines in this table are the historical ones, which started from a 4-frame least-squares
velocity; the fair baselines are in the next table. Only the v1 row is reproducible from this
repository (`results/gate.json`).

| step | h = 8 p50, all | h = 30 p50, all | h = 30 p50, free flight |
|---|---|---|---|
| cv (floor) | 11.2 mm | 40.1 mm | 294 mm |
| bal_g (true g, no contact) | 10.7 mm | 37.0 mm | 42 mm |
| v0: 8-frame history, trained on h = 8 (seed 0; seeds 1-2 read 470 and 500 mm free flight) | 3.9 mm | 14 mm | 416 mm |
| + start-velocity head, trained on h = 30 | 3.3 mm | 11.0 mm | 85 mm |
| + 16-frame history | 2.8 mm | 7.0 mm | 32 mm |
| + 32-frame history | 2.0 mm | 4.3 mm | 24 mm |
| + start-position head, soft sigma ranges (open-loop only, 3 seeds) | 1.2 mm | 2.9-3.0 mm | 29-30 mm |
| + in-loop training, weight 0.3, 10k steps (**v1**, 3 seeds) | **1.3 mm** | **3.0-3.1 mm** | **35-40 mm** |
| ca: quadratic fit of 16 frames (g estimated, no learning, historical) | 7.9 mm | 56.0 mm | 47 mm |

### The baselines, made fair (review, 23 Sep 2026)

The code review showed that starting cv and bal_g from a 4-frame velocity made them weak for no
good reason. With 1.3 mm noise, that start alone costs about 27 mm at 0.5 s, even for a body at
rest. Every baseline now starts from a least-squares fit whose length is chosen on validation
(`python -m lrn.baselines`: cv 16 frames, bal_g 16 with the known gravity removed while
airborne, ca 32).

| baseline (fair start) | h = 8 p50, all | h = 30 p50, all | h = 30, free flight | h = 30, landing |
|---|---|---|---|---|
| cv | 2.6 mm | 7.1 mm | 406 mm | 291 mm |
| bal_g (true g) | 2.4 mm | 6.4 mm | 5.1 mm | 731 mm |
| ca | 4.0 mm | 44.5 mm | 14.4 mm | 722 mm |
| **v1** | **1.3 mm** | **3.0-3.1 mm** | 35-40 mm | **38-40 mm** |

The headline gap shrinks from about 13x to about 2x on all windows. Free flight flips: a parabola
through 32 frames (14 mm) beats the network (35-40 mm). The loop benchmarks do not change, because
the filter estimates velocity itself. The fair picture is the one to publish: analytic models win
where their assumption holds, and the network is the one that holds across regimes.

(The v0 row was measured before the current test windows, which now start at frame 31. The other
rows share one test set; `docs/results.md` has the full tables.)

What each step taught:

1. **Train on the horizon you care about.** Trained on 8 frames, the rollout drifts by 0.5 s
   (36 mm p50 on validation). Trained on 30 frames, the same network holds (11 mm).
2. **Gravity is only as good as the memory.**
   - A quadratic fit to n frames with 1.3 mm noise estimates g to about 0.7 m/s^2 at n = 8. That
     alone costs about 90 mm at 0.5 s (derived), and 85 mm was measured.
   - The fit tightens as n^-2.5, and the measured free-flight h = 30 error fell from 85 to 32 to
     24 mm at 8, 16 and 32 frames.
   - The model infers each trajectory's hidden gravity from its own history. That is the first
     "latent physical state" it holds.
3. **Let the model estimate the start state.** The last observation carries the sensor noise, and
   the least-squares velocity lags by a * 1.5 dt. With learned corrections of both, h = 8 fell
   from 2.0 to 1.2 mm.
4. **Never hard-clamp a zero-initialised log-sigma.** The start-position sigma sat at its clamp
   bound with zero gradient, and coverage read 1.00. A sigmoid range fixed it (regression test in
   `tests/`).

## Known limits of v1

- **Calibration (open-loop).** 1-sigma coverage is right in the dynamic regimes at h = 8
  (0.64-0.75 against 0.683). It is too wide at rest and on the belt (0.82-0.83), and at h = 30 (0.95).
  The fully correlated sum is conservative. In the loop, one noise scale is tuned per model (x4 for v1).
- **Bounces** are the hardest regime: h = 30 p50 of 42-45 mm without g, against 20 mm with g given.
  Restitution is hidden, so the model has to widen its sigma, and it does.
- **Free flight is the network's weak regime.** h = 30 is 35-40 mm, against 14 mm for a quadratic
  fit over the same 32 frames and 5 mm for the ballistic model given the true g. The open-loop-only
  model had 29-30 mm, so the loop training costs a little here. The network has the information
  but not the inductive bias; a physics-informed input or residual is the next step.
- **Scope.** Translation only, bodies that do not collide with each other, clean geometry.

## The loop (v1, `lrn/loop.py`)

A reality model is not a forecaster. It keeps a persistent state of the world, and every frame it
runs **predict, observe, compare, correct**:

- Per body, the state is position and velocity with their covariance, plus the history the network reads.
- The learned network is the filter's **process model**: it supplies the acceleration and Q.
- The innovation's normalised size (NIS) is the model's **surprise**.
- When the body is hidden, the prediction stands and becomes the history. That is **persistence**.

### What the first loop run taught (23 Sep 2026, `python -m lrn.loop`, experiment models)

The network trained open-loop only made a poor process model inside the filter:
- **Filtering:** 2.87 mm, worse than the raw 2.0 mm observations.
- **Short gaps:** identity 0.85 after a 0.1 s gap, below constant velocity's 0.92.
- **Tuning:** its best noise scale sat at the grid edge (x8).

The per-frame acceleration was not individually identified. In free flight it averaged
-5.6 m/s^2 against a true -8.7, because the start-velocity correction had absorbed the rest. At
rest it jittered by 2.3 m/s^2. Only the rolled-out sum was constrained by the open-loop loss.

**Fix: train the process model inside its own loop** (`loop_nll`):
- the same Kalman filter, differentiable, over 60-frame segments with random occlusion gaps;
- the true position scored under the filter's predicted distribution at every frame;
- a correction whenever the frame is seen.

It is added to the open-loop loss (weight 0.3 in v1). With it (experiment, 1 seed, 6k steps), across
0.1 / 0.25 / 0.5 / 1.0 s gaps:

| process model | identity | surprise AUROC, pushes vs landings | filtered error |
|---|---|---|---|
| constant velocity | 0.92 / 0.84 / 0.75 / 0.62 | 0.28 | 1.82 mm |
| quadratic fit (g estimated) | 0.89 / 0.72 / 0.56 / 0.46 | 0.27 | 1.83 mm |
| learned, open-loop only | 0.85 / 0.94 / 0.94 / 0.93 | 0.94 | 2.87 mm |
| learned, loop-trained | 1.00 / 1.00 / 0.98 / 0.95 | 0.995 | 0.84 mm |

The open-loop forecast gives up a little for it (h = 8 p50 1.2 -> 1.6-1.8 mm), and stays far ahead
of every baseline.

The surprise column is the result that matters most:
- To a constant-velocity or quadratic model, a landing is as surprising as an unphysical push, or
  more (AUROC below 0.5).
- The learned model is surprised by the push and not by the landing, because it knows landings.

### Several bodies (`lrn/multi.py`)

- **Setup:** four bodies per scene share one world. Observations are unlabeled, each body is hidden
  for random 0.1-0.75 s gaps, and association is greedy on NIS inside the 99 % gate.
- **Result:** v1 gets 94.4-94.5 % of association decisions correct, with 0.4-0.5 % swaps, and 96 % of
  tracks still own their body at the end. Constant velocity gets 57.9 % correct with 6.4 % swaps,
  and 50 % of tracks at the end (500 scenes, `docs/results_multi.md`).
- **Tried and rejected:** a recovery pass that hands leftover observations to leftover tracks
  without a gate. It made every model worse (baseline swaps 6 % -> 24 %, 300 scenes, historical
  run), because a track that took nothing
  usually belongs to a hidden body. It is off by default and documented in the module.

## Next

1. **Free flight**: close the gap to the quadratic fit with a physics-informed input or residual.
2. **Rotation**, a coarse occupancy window of the scene, and tracker-style velocity errors.
3. **Collisions between bodies** (they pass through each other in v0), and births and deaths of tracks.
4. **Point-cloud observations**, with model points instead of a centroid per body.
5. **Calibration**: a learned per-horizon correlation in place of the fully correlated sum.
