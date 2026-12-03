# LeRealityNet design

## Scope

- **Target:** body dynamics. The network is a process model. At each frame it outputs an
  acceleration plus a per-axis sigma, which is the control input and process noise Q of a Kalman
  filter's predict step.
- **Data:** a built-in simulator (`lrn/sim.py`). Ground truth is exact, and the whole dataset fits in RAM.
- **Compute:** a laptop. One v2.1 model (20k steps) trains in about two hours on a laptop CPU
  (115 min with three in parallel).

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
velocity; the fair baselines are in the next table. The v1 and v1.1 rows reproduce from
`checkpoints/v1/` and `checkpoints/v1.1/` (`python -m lrn.gate --models checkpoints/v1/*.pt`);
`results/gate.json` holds v2.1.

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
- **Result (v1, re-run from `checkpoints/v1/`):** 94.4-94.5 % of association decisions correct,
  with 0.4-0.5 % swaps, and 93 % of tracks still holding their body at its last sighting. Constant
  velocity gets 57.9 % correct with 6.4 % swaps, and 40 % of tracks (500 scenes). v2.1's numbers
  are in `docs/results_multi.md`.
- **Tried and rejected:** a recovery pass that hands leftover observations to leftover tracks
  without a gate. It made every model worse (baseline swaps 6 % -> 24 %, 300 scenes, historical
  run), because a track that took nothing
  usually belongs to a hidden body. It is off by default and documented in the module.

## v1.1: a residual on the parabola (23 Sep 2026, promoted by a pre-registered rule)

- **Two candidates** for the free-flight gap, 2 seeds each, trained in parallel:
  - **(A)** the quadratic fits of the last 16 and 32 frames, and their residuals, as extra inputs;
  - **(B)** the same inputs, with the acceleration head as a correction added to the 32-frame fit.
- **(A) went NaN from the first step.** `sqrt(mean r^2)` has an infinite gradient once a rollout
  extends an exact parabola (r = 0). Fixed with an epsilon, and a regression test was added.
- **(B) was ahead at equal steps** (val h = 30 p50 11.4-12.0 vs 14.3-18.3 mm at step 500), so A was
  stopped and its compute given to B's remaining seeds.
- **The rule was written before the results:** better free flight; no worse than v1 by more than
  0.1 / 0.2 mm on all windows; landing and bounce no more than 5 % worse; loop identity at 1 s at
  least v1 - 0.01; surprise AUROC at least 0.99; multi-body correct at least v1 - 0.5 points.
- **B passed every check** (3-seed means, v1 -> v1.1):

| check | v1 | v1.1 |
|---|---|---|
| free flight, h = 30 | 37.9 mm | 22.1 mm (-42 %) |
| all, h = 8 / h = 30 | 1.27 / 3.05 mm | 1.19 / 2.72 mm |
| landing / bounce, h = 30 | 39.2 / 43.8 mm | 34.5 / 41.9 mm |
| multi-body correct | 94.4 % | 94.1 % (-0.33 points) |
| loop identity at 1 s | 0.95-0.96 | 0.96 |
| surprise AUROC | 0.995 | 0.996 |

The residual starts every prediction from the physics a careful engineer would write down, and
learns only what that physics gets wrong: contact, support, the belt. A parabola alone is still
better in pure free flight (14 mm), so the correction costs a little there.

## v2: a compact, persistent latent per body (23 Sep 2026, same pre-registered rule)

**Why.** The reality-model draft asks for a state that supports prediction "without replaying the
history of inputs". v1 and v1.1 fail that test: they re-read a 32-frame window every step.

**What.** LatentNet (`lrn/latent.py`, 43.8 k parameters):
- Each body carries h, 64 floats. A GRU cell updates it every frame from the filter's normalised
  innovation (zero while the body is hidden, with a seen flag), the filter velocity and the local
  support geometry.
- A head reads (a, sigma_a) from h and the geometry.
- It is trained with the in-loop loss at full weight (1.0), plus the open-loop rollout.
- The burn-in is the loop itself over the observed history.

**Pilot.** At 4k steps and 1 seed it already beat v1.1: forecast 1.0 / 2.3 vs 1.2 / 2.8 mm,
filtering 0.72 vs 0.94 mm. Full training followed: 3 seeds plus the g-given ceiling, 10k steps,
about 58 min each with four in parallel on a laptop CPU.

**Rule check, 3-seed means, v1.1 -> v2.** Every check passes, most by a wide margin (identity at the
0.1 s gap is a tie):

| check | v1.1 | v2 |
|---|---|---|
| all, h = 8 / h = 30 | 1.19 / 2.72 mm | 0.94 / 2.17 mm |
| free flight, h = 30 | 22.1 mm | 10.9 mm (now below the quadratic fit's 14.4) |
| landing / bounce, h = 30 | 34.5 / 41.9 mm | 26.8 / 38.0 mm |
| loop identity at 1 s | 0.96 | 0.97 |
| surprise AUROC | 0.996 | 0.999 |
| filtering | 0.79-0.94 mm | 0.56-0.57 mm (after the tie-break fix) |
| multi-body correct / swaps | 94.1 % / 0.5-0.8 % | 96.9-97.4 % / 0.02 % (after the tie-break fix) |

**What the latent keeps** (`lrn/probe.py`, `docs/results_probe.md`):
- A linear probe decodes the hidden gravity from v2's h with R² 0.61 / 0.45 / 0.36 after 45 / 90 /
  150 frames (v2 at the time; the published table is v2.1's: 0.58 / 0.42 / 0.34).
- The v1.1 MLP's hidden features give 0.42 / 0.31 / 0.22, and the raw window 0.10 / 0.02 / 0.00.
- After landing, the window no longer shows gravity, and the latent keeps more of it than the MLP
  (R² 0.36 vs 0.22 at 150 frames), though it also decays. This is linear decodability from one
  seed, and it does not show the model uses the variable: a first, weak step toward the draft's
  "which hidden variables explain apparently random behavior".
- Friction is not decodable from any state.

**H1 with a latent.** Holding a stale state (truncate) is the worst option: a forecast of 55-90 mm
from 5 frames after reappearance, and an NLL of +130 to +189 per observation. Reset is next
(11.2-11.5 mm). Persisting gives 2.4-2.7 mm.

**Second review (23 Sep 2026) fixed four harness defects**, with every conclusion unchanged:
- **H1's forecast** re-ran a burn-in on a synthetic history buffer instead of continuing the loop's
  own state. That inflated truncate and reset to 621-644 and 157-266 mm.
- **H2's last-position ablation** used the predicted mode's tight gate. It now tunes its own scale.
- **Bootstrap intervals** resampled windows as if independent. They now resample trajectories,
  and the intervals are about 5x wider.
- **Noise-scale ties** went to the grid edge: v2 seed 0 got x8 on a 2-in-4,000 margin. Ties now go
  to the smallest scale.

## v2.1: the same model, trained twice as long (24 Sep 2026, same rule)

v2's validation curves were still falling at 10k steps (best checkpoint at 9000-10000 for every
seed), so the same model was trained for 20k steps, 3 seeds. 3-seed means, v2 -> v2.1:

| check | v2 | v2.1 |
|---|---|---|
| all, h = 8 / h = 30 | 0.94 / 2.17 mm | 0.90 / 2.05 mm |
| free / landing / bounce, h = 30 | 10.9 / 26.8 / 38.0 mm | 8.7 / 19.0 / 37.1 mm |
| loop identity at 1 s, AUROC | 0.97, 0.999 | 0.97, 0.999 |
| multi-body correct | 97.2 % | 97.1 % |

It passed every check and became the default (`checkpoints/v2.1/`; v2 is kept). The published tables
are v2.1.

## Actions: a variant, not the default (24 Sep 2026)

**What.** `LatentNet(actions=True)` reads each frame's commanded velocity impulse, in the head and in
the memory update. It is trained with 50 % of training trajectories pushed once, with every push
announced (`--train-kicks 0.5 --actions`, 3 seeds, 10k steps).

**Does it use the action?** Yes (`docs/results_actions.md`, pushed scenes, 3 seeds):
- announced: 92.4-93.0 % of associations correct, median push NIS 6.9-7.1, 28 % of pushes flagged;
- unannounced: 70.8-71.0 %, NIS 229-233, 99.8 % flagged, about the same as v2.1 (70.0-70.8 %,
  NIS 236-238, 99.8-99.9 % flagged).

**Does it cost anything elsewhere?** Yes. Standard benchmarks with no pushes, 3-seed means, v2 ->
v2-actions:

| check | v2 | v2-actions |
|---|---|---|
| all, h = 8 / h = 30 | 0.94 / 2.17 mm | 0.96 / 2.24 mm |
| free / landing / bounce, h = 30 | 10.9 / 26.8 / 38.0 mm | 12.1 / 33.1 / 40.4 mm |
| multi-body correct | 97.2 % | 96.9 % |
| identity 1 s, AUROC | 0.97, 0.999 | 0.97, 0.999 |

**Supplied physics instead.** With the filter adding the announced impulse to its velocity (v2.1
unchanged), announced pushes reach 83.8-85.0 % of associations correct (median push NIS 4.8-5.2,
20-26 % flagged), at no cost to ordinary accuracy. This is now the default for any model that does not read actions.

**Decision.** Landings got 23 % worse, so the model without actions stays the default (v2, now
v2.1) and v2-actions ships as a variant.
It is the same pattern as training with unannounced pushes (open problem 4): half-pushed training
data makes the model hedge.

Two unannounced-pushes pilots, 4k steps each, both rejected:

| pushed in training | under pushes | ordinary scenes | identity at 1 s | AUROC |
|---|---|---|---|---|
| none (the v2 pilot) | 71.9 % | 96.5 % | 0.96 | 0.998 |
| 10 % | 74.0 % | 95.0 % | 0.91 | 0.994 |
| 30 % | 77.4 % | 94.1 % | 0.88 | 0.989 |

## Point clouds, step 1: a synthetic stereo rig and a classical frontend (24 Sep 2026)

This is the start of benchmark v1's point-cloud observations (`lrn/cloud.py`, `python -m lrn.cloud`).

**Renderer.** Two stereo depth cameras on either side of the belt, about 1.4 m from its end region,
70° field of view, 320 x 240 rays each (about 6 mm between rays there). Every ray is intersected
with the boxes and the belt block (top, sides, end face) and the floor, and the nearest hit is kept:
- only visible faces are sampled, and occlusion is exact;
- stereo noise is sigma_z = z² sigma_d / (f B), with f = 640 px, B = 0.12 m, sigma_d = 0.2 px (about
  5 mm at 1.4 m), applied along the ray;
- 5 % of pixels are dropped;
- each point keeps its true source for scoring.

**Classical frontend** (the baseline a learned point encoder has to beat):
- remove the known support surfaces within 3 sigma of each point's stereo noise;
- take connected components of 3 cm voxels;
- per cluster: centroid, axis-aligned extent, point count.

20 scenes x 4 bodies, 740 frames:

| detected | merged clusters (two bodies) | false detections | points per detection | centroid bias to the true box centre |
|---|---|---|---|---|
| 82 % | 33 | 0 per frame | 104 (median) | 17 mm median, 25 mm p90 |

The centroid of a partial view is pulled toward the visible faces, and the noise-scaled removal also
trims the bottom of small boxes. For 2-8 cm boxes that bias is large, and it is exactly what the
point encoder of step 2 should learn to remove.

Bugs the render check found in the frontend itself:
- the belt block's side faces were not treated as support: about 7,000 points, two false clusters
  per frame;
- a fixed 1.5 cm tolerance was below the stereo noise at the far end of the scene.

## Point clouds, step 2: a learned measurement model (24 Sep 2026)

**What.** PointObsNet (`lrn/pointenc.py`, `python -m lrn.pointenc`) reads one detected cluster:
- each point as its position relative to the cluster centroid plus the unit direction to the camera
  that saw it;
- a shared per-point MLP, then a max-pool (PointNet).

It returns a correction of the centroid toward the object's true centre, a per-axis sigma (the
Kalman filter's measurement noise R, per observation), and the object's half-extents. It is trained
on rendered scenes against the truth: 150 scenes, 17,447 single-body clusters, 3k steps, about a
minute of training after about 5 min of rendering.

**Measurement** (40 held-out scenes, 4,964 objects, `docs/results_pointenc.md`):

| measurement | position error p50 / p90 | extent error (mean) |
|---|---|---|
| classical centroid + bounding box | 17.6 / 24.5 mm | 6.2 mm |
| PointObsNet | 1.5 / 6.4 mm | 1.4 mm |

Sigma coverage is 0.84 / 0.98 at 1 / 2 sigma.

**Tracking from point clouds** (60 single-body test trajectories, 82.5 % of frames observed; the
same Kalman loop; the centroid's R is its measured error variance):

| measurement | process model | filtered error p50 / p90 | 0.5 s forecast from frame 100 (median) |
|---|---|---|---|
| centroid | constant velocity | 17.0 / 25.5 mm | 27.5 mm |
| centroid | v2.1 | 10.4 / 25.7 mm | 23.6 mm |
| learned | constant velocity | 1.4 / 7.1 mm | 48.2 mm |
| learned | v2.1 | 0.5 / 5.6 mm | 1.3 mm |

The measurement model fixes where the object is, the process model where it is going; each needs
the other. The forecast median starts at frame 100, when many bodies are at rest, so it is lenient.

**Caveat, stated plainly.** The boxes are axis-aligned (the world has no rotation), and most rest on
a known support. Inferring the centre and size of an axis-aligned box from two views of its faces is
much easier than for rotated, irregular real objects. Real captures will be harder, and rotation is
the next world extension.

## Point clouds, step 3: attention attribution and track births (24 Sep 2026)

**What.** AttendNet (`lrn/attend.py`, `python -m lrn.attend`) replaces clustering and association.
- Every foreground point is scored against every live track. The inputs are the point's position
  relative to the track's *prediction*, that prediction's sigma, the track's extent attribute and
  the direction to the camera that saw the point.
- A softmax over the tracks plus one "nobody" slot attributes the point.
- A track's points go to PointObsNet (step 2) for its measurement.
- Unclaimed points are clustered, and a cluster far from every track is born as a tentative track.
- The extent attribute replaces the true box sizes in the process model's input.

It is trained on rendered frames against the true point labels, with track beliefs drawn around the
truth: sigma 1 mm-4 cm, some off by 3 sigma, 30 % off by 2-15 cm (a lost body), unknown extents,
missing and ghost tracks. Rendering takes about 4 min and training (4k steps) about 2 min on a
laptop CPU; the checkpoint is `checkpoints/cloud/attend.pt`.

**Result** (50 test scenes x 4 bodies, sim groups seed 2, `docs/results_attend.md`; v2.1 and
PointObsNet in every pipeline):

| scenes | pipeline | correct | swapped | missed | position error p50 / p90 | correct after the push |
|---|---|---|---|---|---|---|
| clean | clusters, 99 % gate | 78.3 % | 0.4 % | 21.4 % | 1.6 / 19.2 mm | - |
| clean | clusters, gate tuned on validation | 97.0 % | 1.1 % | 1.9 % | 1.0 / 8.1 mm | - |
| clean | attention | 98.7 % | 0.5 % | 0.7 % | 1.0 / 7.9 mm | - |
| clean | oracle (true labels) | 100 % | 0 | 0 | 1.0 / 6.7 mm | - |
| pushed | clusters, 99 % gate | 59.1 % | 0.3 % | 40.5 % | 4.1 / 327 mm | 3.4 % |
| pushed | clusters, gate tuned on validation | 92.0 % | 1.2 % | 6.8 % | 1.4 / 24.4 mm | 77.4 % |
| pushed | attention | 97.4 % | 0.1 % | 2.6 % | 1.3 / 13.7 mm | 92.7 % |
| pushed | oracle (true labels) | 100 % | 0 | 0 | 1.2 / 9.7 mm | 100 % |

No pipeline confirmed a track on support clutter.

**What we learned along the way:**
- **The 99 % NIS gate is brittle with a learned measurement model.** PointObsNet's sigma and v2.1's
  covariance both claim millimetre precision, so a small bias throws the true cluster out of the
  gate for long stretches. Merged clusters explain only 1.8 % of visible body-frames.
- **So the cluster baseline was tuned.** On validation (sim seed 1, 15 scenes) wider gates were
  better, clean and pushed; the tuned 10^4 is in effect nearest-neighbour association inside a scene.
  Against that baseline, the first attention model (errors up to 3 sigma in training) lost under
  pushes: 86 % correct against 92 %.
- **Training on lost bodies fixed it.** Drawing 30 % of the training beliefs 2-15 cm off, whatever
  their stated sigma, took the pushed validation scenes from 86 % to 99.7 % correct. 30 % was chosen
  on validation over 10 %.

**Caveats:**
- The test is easier than the real world: one training seed, axis-aligned boxes, bodies in separate
  lanes that never collide, and a known support geometry.
- The remaining gap to the oracle (2.6 % missed under pushes) is where the next work is.
- Births work as a safety net (coverage 98-99 %), but a re-acquired body gets a new identity:
  re-identification of a born track with a lost one is not done.

## Real takes: the first recording (24 Sep 2026)

**What.** `lrn/take.py` reads recordings in the format of Movendi's multi-camera capture pipeline
(`movendi-cloudtake-1`, `docs/data_format.md`). Each take holds fused clouds from four calibrated
stereo cameras at 30 fps, in the belt frame, with per-point labels. The first take is 8.6 s long,
with one green object of about 7 cm crossing the belt in 2.5 s (first taken for a box; it is an
irregular plastic ball, see "World v1 and model v3"). Only label 2 moves, so it is used as
"object" (the class names are inferred). A label-free mode (background = voxels occupied in at
least half the frames) agrees with the labels on 73 of 76 frames, with 6 small spurious blobs and a
13 mm centroid offset, so the delivered labels are the default.

**Scoring without truth.** The loop scores itself against observations it has not seen yet:
innovation NIS, open-loop forecasts at 0.25 / 0.5 s compared with the next observations, and a
0.5 s hide mid-track.

**Zero-shot result: v2.1 lost to constant velocity.** On the take's centroid, the 0.5 s forecast
error is 89 mm for v2.1 (given the object's measured box extents; 82 mm with a sphere's, as in the
v3 section) and 36 mm for constant velocity, and v2.1's innovations fall outside the
99 % gate 12 % of the time. The error is along the belt (73 mm) and across it (43 mm), not in
height.

**Not the frame rate.** v2.1 runs at 60 Hz, so a 30 fps take is one unobserved model step per
frame. On simulated belt trajectories its 0.5 s forecast is 1.7 mm at 60 fps, 1.8 mm at 30 fps
and 1.9 mm at 20 fps. The unobserved step must still go through the loop's persist update: skipping
it put v2.1 into a vertical limit cycle (about 1 m/s up and down), which a first version of
`lrn/take.py` did. Training with every-other-frame observation (a rate augmentation) was tried
and made no difference once that was fixed, so it was removed.

**The physics.** Fitting the simulator's own physics to the real track (frames 116-165, x and y):
- with the benchmark's friction range (0.2-0.8), the best fit has an RMS error of 46-61 mm;
- with friction 0.01-0.02 it is 17-19 mm;
- a per-axis quadratic fit is 6 mm.

The box approaches belt speed slowly (0.78 to about 0.5 m/s over 2 s), and it keeps drifting
sideways at about 0.07 m/s, a steady ~8 degrees off the belt axis. In the simulator a body snaps to
belt speed within about 0.1 s, and sideways motion always dies. The motor stream records only the
conveyor's run bit (running throughout), not its speed.

**Fine-tunes from v2.1** (4k steps, lr 5e-4; real take, centroid, 0.5 s forecast, median per
axis x / y / z and norm):

| process model | along the belt | across | height | norm | reappearance after 0.5 s |
|---|---|---|---|---|---|
| constant velocity (sigma_a 10) | 23.1 | 15.4 | 7.7 | 36.1 mm | 22 mm, in the gate |
| quadratic fit (32 frames) | 16.8 | 23.2 | 12.5 | 50.7 mm | - |
| v2.1 | 72.6 | 42.5 | 9.2 | 89.4 mm | 99 mm, outside |
| + slippery belts (half the scenes, friction down to 0.01) | 27.8 | 55.1 | 9.2 | 67.2 mm | 75 mm, outside |
| + slippery and skewed belts (up to 10 degrees) | 43.6 | 57.1 | 9.1 | 73.4 mm | 26 mm, in the gate |

- **Slippery belts fixed the along-belt axis** (73 -> 28 mm), at a small cost in simulation (the
  60 fps validation score 1.25 -> 1.31 mm).
- **Neither fixed the across-belt axis.** The real sideways track is not a steady skew: y rises
  for 0.4 s, falls for 1.3 s, then rises again. The box's measured x-extent varies (3.0-3.9 cm),
  which points to the box turning, and the simulator has no rotation.
- **Skew was removed.** It did not help across the belt and cost accuracy in simulation.
  `train --mu-min` (slippery belts) and `train --init` are kept.
- **No checkpoint is shipped.** All three directions were chosen on the same single take, so these
  numbers are a diagnosis, not a result. Held-out takes are needed before any model is called
  better on real data.

**What this take says about the next step.** The sim-to-real gap is in the dynamics, not in the
reader, the frame rate or the measurement. Closing it needs:
- rotation in the world;
- takes that differ (belt speeds, objects, sideways motion);
- self-supervised training on real takes, where the loop scores its own predictions against the
  next observations: the same objective as in simulation, with observations in place of truth.

## World v1 and model v3: rotation, guide rails (25 Sep 2026)

**Why.** The first real take's object is not a box but an irregular plastic ball, about 7.5 cm across (seen in
its coloured points). It rolls: a rolling ball does not snap to the belt's speed, it keeps a speed
of its own relative to the belt. It also bounces between the guide rails of a belt channel about
18 cm wide between the rails' inner faces (21 cm of visible belt). At its two widest swings its centre stops 4 mm short of a rail and turns back.
- Fitting the simulator to the track, a rolling sphere with ordinary friction (0.5) and rolling
  resistance 0.02 fits as well as a sliding box needed with an implausible friction of 0.01.
- Adding the rails cuts the sideways error from 37 to 26 mm.
- The rest (rail contacts changing the ball's spin, a ball that is not a sphere) the simulator
  does not model.

**World v1** (benchmark v1, `docs/benchmark.md`; the v0 sets are bit-identical):
- half the bodies are rolling spheres (contact friction spins them up; rolling resistance is
  hidden);
- boxes spin about the vertical axis;
- half the belts run between guide rails;
- the renderer draws turned boxes, spheres and rails;
- ObjectNet (`lrn/objects.py`) measures kind (97.6 %) and heading (2 degrees).

**A bug found by review (25 Sep, 02:40).** The first rails held any body below their top whose side
crossed a rail, including bodies that had gone *over* a rail and landed outside the channel: those
were put back inside, up to 30 cm in one substep (65 of 986 railed test trajectories, 7 %). Rails
now hold only bodies whose centre was inside the channel. v3 was retrained on the corrected world
and every v1 table regenerated; the numbers in this section are the corrected ones unless marked.

**Model v3** is v2.1's architecture, and it also reads v1's geometry: the shape (sphere or box, as
given or as measured) and the rails (whether they are there, the distance to each, their height).
It is trained on world v1: 20k steps, 3 seeds, about 3.4 h each on a laptop CPU, with four runs
at once. The ablation `v3_shape_blind` reads the rails but not the shape.

**Pre-registered checks, all passed:**

| check | v2.1 (3 seeds; loop rows: seed 0) | v3 (3 seeds) |
|---|---|---|
| world v0 gate, 0.5 s p50 (no regression: at most 1.05 x) | 2.04-2.06 mm | 2.04-2.06 mm (1.00 x) |
| world v1 gate, 0.5 s p50: all / spheres / boxes | 7.7-8.0 / 22.7-24.6 / 1.9 mm | **4.4-4.5 / 7.0-7.3 / 1.9-2.0 mm** |
| world v1 loop: identity after a 1 s occlusion | 0.88 | **0.95** |
| world v1 loop: filtered error p50 | 0.88 mm | **0.60-0.61 mm** |
| world v1 loop: surprise AUROC (pushes vs landings) | 0.998 | 0.999 |

(Before the rail fix, v2.1's v1 surprise AUROC was 0.971: the teleports read as surprises.)
The tables are in `docs/results_gate_v1.md` and `docs/results_loop_v1.md`.
- **On v0,** v3 is better in free flight (7.7 vs 8.7 mm) and slightly worse on bounces (38.0 vs
  37.1 mm). Multi-body identity on v0 is 97.4-97.7 % against 96.9-97.5 %.
- **Attention with ObjectNet measurements** in world v1, sizes and kinds measured
  (`docs/results_attend_v1.md`): 97.1 % correct on clean scenes and 95.8 % under pushes (88.4 %
  after the push), against 95.7 % and 91.3 % for clusters with the tuned gate.
- **Motion states** in world v1 (`docs/results_states_v1.md`): balanced accuracy 0.94 with the
  memory, against 0.81 from the filter's state.

**The shape input.** In simulation it helps a little on spheres: 7.0-7.3 mm against 7.3 mm for the
shape-blind ablation (4.4 against 4.6 mm overall). The memory infers rolling from the motion.

**On the real take** (0.5 s forecast from the centroid; v3 is told a sphere between the rails, the
channel measured from the rails):

| model | p50 | p90 | reappearance after a 0.5 s hide |
|---|---|---|---|
| constant velocity | **36 mm** | 79 mm | 22 mm, in the gate |
| v2.1 | 82 mm | 167 mm | 90 mm, outside |
| v3 (3 seeds) | 44-45 mm | 77-84 mm | **18-29 mm, in the gate** |
| v3 shape-blind | 50 mm | 80 mm | 24 mm, in the gate |
| v3 told "box" | 67-92 mm | 88-192 mm | 70-81 mm, mostly outside |

- **The channel.** It first came from the belt-labelled points, giving a half-width of 0.104 m, but
  the belt is visible a little way under the rails.
  - Measured from the static structure beside the belt (`Take._belt_from_labels`), the rails' inner
    faces give a half-width of 0.089 m and a height of 6.6 cm.
  - The ball turns back where a sphere of 3.7 cm radius would touch those faces, within the
    centroid's own bias.
  - That is a measurement of the rig, not a fit to the track. (The v3 trained before the rail fix
    scored 41-45 mm here, p90 64-73 mm.)
- **Split by axis,** v3 is better than constant velocity along the belt once settled (about 10 mm
  against 7-38 mm). Its remaining error is across the belt, near the rails.
- **Overall,** v3 almost halves v2.1's error on real data and ties constant velocity at p90. It
  still loses at the median, by about 8 mm.
- **The kind matters** in the wrong direction: telling v3 "box" doubles its error. The kind head
  reads it right on this take (P(sphere) 0.84-0.92).
- **The measurement matters, and it interacts with the model.** Each row below is scored against
  its own measurement source's later observations. With no truth, the rows cannot be compared with
  each other; the two columns can. 0.5 s p50, v3 told "sphere", ObjectNet trained on the take's
  own rig:

  | measurement | constant velocity | v3 (3 seeds) |
  |---|---|---|
  | raw centroid | **36 mm** | 44-45 mm |
  | ObjectNet | 55 mm | **27-35 mm** |

  - The raw centroid is smooth but biased (about 4 mm high, toward the visible cap), and it suits
    constant velocity.
  - ObjectNet's centre jitters more but sits where a sphere's centre should be. There, v3's contact
    and rolling physics win clearly.
  - ObjectNet's sigma is too small on real points (NIS p50 10-13, gate violations about 50 %), so
    the filter over-trusts it. Its R needs calibrating on real data.
  - Segmentation-noise training (`objects --augment`) cut its jitter (x 3.7 -> 2.7 mm, y 2.2 ->
    1.2 mm), but its kind head then called the ball a box (P(sphere) 0.23, against 0.82 without;
    clean simulated accuracy unchanged at 97.8 %). It is kept as an option, not shipped.
- One take, one object: a diagnosis, not a result. Held-out takes are needed.

## Real takes as a held-out test set (25 Sep 2026)

**Data.** 24 takes from one session of 25 September (copied from the shared take store; not in the
repo), each 8-19 s at 30 fps, 9,754 frames in all. Several small objects (irregular plastic balls, 4-7 cm)
move slowly (0.07-0.4 m/s), in both directions, often reversing. It looks like objects rolled by hand
on a slow or stopped belt, a different regime from the first take. The belt channel is the same
(rails measured at a half-width of 0.090 m, 4.7 cm high).

**Tracks** (`lrn/tracklets.py`).
- Per frame, the labelled object points are clustered (2 cm).
- **Hands are labelled "object" too.** A person pushes the balls, which explains the back-and-forth
  motion. A cluster reaching more than 10 cm above the belt (a hand or an arm), or wider than 10 cm
  (two balls merged), is not a single object and is left out. The rule was set from geometry
  before any new scores were seen.
- Clusters are linked over time: each track predicts its next position at constant velocity,
  clusters are taken greedily by distance inside a gate, an unclaimed cluster starts a track, and a
  track ends after 6 missed frames.
- A track is kept if it is seen for at least 1.5 s and moves at least 15 cm.
- Each track is turned so that it moves toward +x, which is harmless when the belt is slow.

**The split, fixed before any training:** takes sorted by name, every third one is the test set
(8 takes, 25 clean tracks, 1,389 forecasts). The other 16 takes (41 tracks) are for training and for
tuning each model's noise scale. For fine-tuning, every third training take is set aside for
validation (early stopping).

**Result** (`docs/results_real_takes.md`; 0.5 s forecast error against the observation that then
arrives, the object's centroid; paired bootstrap 95 % intervals over tracks):

| model | p50 | p90 | vs constant velocity: p50 / p90 difference |
|---|---|---|---|
| constant velocity | 51 mm | 169 mm | - |
| v2.1 | 56 mm | 184 mm | not significant |
| **v3** | **38 mm** | **144 mm** | [-21, +0.3] / **[-36, -12] mm** |
| v3 + self-supervised, early-stopped (3 seeds) | 52-55 mm | 119-130 mm | [-17, +28] / [-72, -10] mm |

- **v3 is the best model on held-out real data.** It is told the object is a sphere between the
  rails, and the rails are measured from the rig. Its median is 26 % below constant velocity's
  (just short of significance with 25 tracks), and its tail is significantly better.
- **Self-supervised fine-tuning does not help the median here.**
  - It is trained on 31 clean tracks (2,251 observations) at lr 1e-4, and early-stopped on the
    validation takes.
  - On validation, the median fell from 57 to 46 mm (steps 750-1000).
  - On the test takes, its median is worse than v3's (difference [+0.4, +32] mm over the seeds),
    and its p90 better (119-130 against 144 mm, marginal).
  - Five validation takes are too few to steer it. In simulation, with thousands of trajectories,
    the same objective matched supervised fine-tuning.
- **Co-training with simulation** (`--cotrain 1.0`: every fine-tuning batch also holds simulated
  world-v1 sequences, 2,000 trajectories observed at 30 fps with 3 mm noise; `docs/results_real_takes_cotrain.md`).
  The three seeds agree closely (p50 49-50 mm, p90 134-135 mm), but the median is still worse than
  v3's (difference [+1, +18] mm).
- **Why fine-tuning hurts the median here** (measured on the test tracks):
  - It barely changes where the model predicts the object goes: over 0.5 s it predicts a move of
    86 mm against v3's 89 mm, where the actual median is 90 mm.
  - It nearly doubles the model's own sigma (200 against 116 mm; 94 % of errors fall within 1
    sigma, against 85 %). On hand-pushed balls that is a correct lesson ("this motion is
    unpredictable"), and the likelihood rewards it.
  - The hypothesis was: in the filter, that sigma is also the process noise, so the filter trusts
    each noisy observation more, its velocity estimate jitters and the median forecast suffers.
    Decoupling the two refutes it (below): the fine-tuned models lose to v3 with a fixed filter
    noise too.
  - The objective does its job; it optimises a different target than median error.
- **Motion-only fine-tuning** (`--motion-only`, lr 1e-3): only the rows of the output layer that
  give the acceleration are trained; the memory, the hidden layers and the sigma rows are frozen.
  - For seed 0, early stopping rejected every fine-tuned state and kept v3, as designed.
  - Seeds 1 and 2 are worse than v3: median 57 and 49 mm on the test takes, 76 mm out of session.
  - Training at that rate was unstable: validation scores swung from 57 to 78 mm.
- **A separate filter noise: a negative result** (`--filter-noise fixed|both`,
  `docs/results_real_takes_filter_noise.md`). The filter's process noise becomes a fixed sigma_a,
  tuned on the training takes, and the model gives only the mean acceleration. Pre-registered rule:
  adopt it if it beats v3 with its own sigma scaled (q_scale) on the test median, with the bootstrap
  interval below zero. It does the opposite:
  - v3: 46.5 against 38.2 mm, difference [+3, +12] mm; p90 157 against 144 mm. Out of session:
    33 against 26 mm, p90 120 against 71 mm.
  - The fine-tuned models: 54-57 mm, worse than with their own sigma (49-50 mm), so their loss to v3
    is not the filter coupling.
  - The best fixed sigma_a is 1 m/s^2, checked below the grid edge (0.1-0.5 are worse on the
    training takes).

  The model's per-state sigma is worth keeping in the filter: it widens the covariance where the
  motion is uncertain (contacts, rails, a hand) and narrows it where it is not, which one number
  cannot do. The option stays as an ablation. Extending the q_scale grid to 32 leaves v3 at 8
  (v2.1 moves to 32, with the same test median, 57 mm).
- **Tuning the measurement noise: a negative result, and what the centroid error looks like**
  (`--tune-obs`, `docs/results_real_takes_obs_noise.md`). The filter assumes a 10 mm centroid std,
  never measured. Two tests, with the rule fixed before the run: adopt a new value only if v3's test
  median beats 38.2 mm with the bootstrap interval below zero.
  - **Measured** from the training tracks' second differences (robust, `tracklets.centroid_noise`):
    0.8 mm frame to frame, twelve times less than assumed.
  - **Tuned jointly** with the process noise (5 measurement stds x 7 q_scales, training takes): v3
    picks 5 mm and q_scale 2, 45.2 against 46.6 mm on training, but 41.4 against 38.2 mm on the
    test takes (difference [+0.9, +6.4] mm): the second parameter overfits 16 takes. Out of session
    it reads 22 against 26 mm (1 track, not enough to count). Constant velocity keeps 10 mm, v2.1
    moves to 5 mm (54 against 57 mm, still behind constant velocity). Rejected; 10 mm stays.
  - **Why a 0.8 mm sensor wants a 5-10 mm filter setting.** The residual of a local quadratic grows
    with the window: 0.4 mm MAD over 0.17 s, 1.3 mm over 0.5 s, 2.3 mm over 1 s, 4.4 mm over 2 s.
    White noise would stay flat. The error that matters is slow: a centroid that drifts as the
    visible surface changes, or motion that is not smooth over half a second (hand pushes, rail
    contacts). Without ground truth the two cannot be told apart here. A white-noise R is the wrong
    model either way, and a larger R is the filter's way to absorb it. The principled fix is a slow
    bias state in the measurement model, which needs ground truth (a marker, or a second sensor) to
    validate.
- **Correction (27 Sep 2026).** From 26 Sep 00:04 until 27 Sep, the files out/models/v3_real_selfsup_s0-2
  held the co-trained fine-tune: the co-training run had saved under the plain fine-tune's names and
  overwritten it. The analyses in this section that loaded those files after the co-training run (the
  separate filter noise's "fine-tuned models" row, and the out-of-session "fine-tuned" scores) describe
  the co-trained fine-tune. The plain fine-tune was re-run on 27 Sep: 52-56 mm on the test takes, and
  104-118 mm on the other session (docs/results_sim2real.md). Neither changes a conclusion here.
- **What works on this much real data is the one-number adaptation.** Four fine-tuning variants (real
  only, early-stopped, co-trained, motion only) never beat v3's median on 31 clean tracks. Tuning
  v3's single noise scale on the real training takes does, robustly: it gives the 38 mm test median,
  and it turns the first take from a loss against constant velocity (45 against 36 mm) into a win
  (26 against 29 mm). Weight fine-tuning needs far more real tracks: the 243 clean takes of 16-23
  September are the obvious source.
- **Out of session.** The 23 September take is a different day, rig position and object handling,
  and was never used for training or tuning (1 track, 22 forecasts; small). Scored with each
  model's noise scale as tuned on the 25 September training takes (0.5 s p50 / p90):
  - constant velocity 29 / 111 mm;
  - **v3 26 / 71 mm**;
  - v2.1 77 / 81 mm;
  - v3 fine-tuned on 25 September (3 seeds) 47-65 / 67-86 mm.

  With a noise scale tuned on real data, v3 now beats constant velocity on the take where it first
  lost (45 against 36 mm with the simulator's noise scale). The fine-tuned models transfer worse:
  they learned the session's uncertainty.
- **A correction.** An earlier run, before hands and merged pairs were filtered, showed
  fine-tuning cutting the p90 from 206 to 156-165 mm. That gain came largely from learning those
  erratic tracks. On clean single-object tracks it does not carry over to the median.
- **Tuned on real data, the learned models want more process noise** (q_scale 8 for v3, against 2
  in simulation). Constant velocity prefers sigma_a 3 over the simulator's 10.
- **Measured with ObjectNet's centres** instead of the centroid (unfiltered run), v3 beats constant
  velocity by a wider margin (56 against 71 mm). One of the three fine-tuning seeds diverged there.
- **The objects are irregular plastic balls** (earlier versions said fruit). An ObjectNet trained on this session's rig reads them as boxes,
  a kind-head sim-to-real miss. The rig was moved or recalibrated between 23 and 25 September.
- **Limits:**
  - one session and one rig;
  - the centroid as the reference;
  - 25 test tracks, so the intervals are wide;
  - the fine-tuned checkpoints stay in `out/models/`.
- **Next:** the 243 clean single-object takes of 16-23 September on the shared store, for enough
  training and validation data.

## Self-supervised training on observations (25 Sep 2026)

**Why.** Real takes have no ground truth. A reality model does not need it: every observation is
first predicted, and the prediction is scored when the observation arrives.

**What.** `lrn/selfsup.py` has the training objective of `lrn/train.py` with observations and their
measurement variance R in place of the truth:
- **in the loop:** each observation under the filter's predicted distribution N(p', P' + R);
- **open loop:** the next 0.5 s of observations under the model's own rollout.

Observation sequences come from simulations (`from_sim`) or from measured takes (`from_take`).
Unobserved frames are interpolated between observed ones, and windows end on an observed frame, so
no value comes from the future.

**The experiment: a shift that only unlabelled data reveals.** v2.1 was trained on belts with
friction 0.2-0.8. The target world has slippery belts (half the scenes down to 0.01, as the first
real take first suggested).
- Fine-tune v2.1 on 4,000 target trajectories, **observed at 30 fps with 1.3 mm noise and no
  truth**.
- As the reference, fine-tune it on the same trajectories' truth at 60 fps (`lrn/train.py`).
- Both get 3k steps. Test on 1,000 held-out target trajectories (`docs/results_selfsup.md`):

| model | 0.5 s error p50, slippery scenes | p90 | all scenes p50 |
|---|---|---|---|
| v2.1, no fine-tune | 15.5 mm | 120 mm | 4.85 mm |
| **self-supervised (observations only)** | **7.4 mm** | **61 mm** | 4.14 mm |
| supervised (truth) | 7.1 mm | 60 mm | 3.95 mm |

Self-supervision recovers about 97 % of the supervised gain on slippery scenes, from half as many
observations and without the truth. A second fine-tuning seed (`docs/results_selfsup_s1.md`) gives
7.46 mm self-supervised against 7.61 mm supervised (p90 61 against 65 mm): across seeds, learning
from observations matches learning from the truth here. This is the path for partners' takes: they
can improve the model without labels.

## v4: simulation and real takes, co-trained from scratch; not promoted (27 Sep 2026)

v3's architecture, trained from scratch on world v1 and, at every step, on a batch of real training
takes by the self-supervised likelihood of the observations (`train --real TAKES --real-weight
0.5`). The real tracks come from the 11 fit takes, linked with `tracklets.TRAIN` (the view linking
without hands): 71 tracks, 4,517 observations. The checkpoint kept is the best on 5 real validation
takes among those within 5 % of the best simulated validation score. Both rules were set before
training.

- **Real test** (3 seeds): median 43-55 mm against 38-42 for v3, significantly worse for two seeds;
  p90 124-138 against 139-151 mm; out of session 49-122 against 26-40 mm.
- **Synthetic benchmark:** 10-17 % worse than v3.
- **Not promoted.** With real weight 2.0 (1 seed) the median is 67 mm.
- The best real-validation checkpoints came early (steps 1,500-2,000, 42-45 mm on validation), when
  the simulated physics was still poor (3-4 times v3's synthetic error); the 5 % rule excluded them.

v4 is one arm of a wider comparison (real only, fine-tuned, co-trained, matched sensor, deployment
scenes only, less synthetic data) and of an analysis of whether synthetic validation predicts real
performance: see [sim2real.md](sim2real.md). v3 stays the default.

## Motion states from the memory (25 Sep 2026)

**What.** `lrn/states.py`: per frame, the simulator's truth gives four states:
- **static:** on a support, under 2 cm/s;
- **carried:** moving with the surface, within 2 cm/s of it;
- **moving:** on a support but moving relative to it (sliding, or a sphere rolling);
- **airborne.**

A logistic regression reads either the filter's state (velocity, speed, height above the support,
shape) or that plus the model's 64-float memory. It is fit on half the trajectories and scored on
the other half. Telling "carried" from "moving" needs the belt's speed, which is hidden.

**Result (v2.1, world v0, 3,000 trajectories, `docs/results_states.md`):**

| features | balanced accuracy | recall "moving" | recall "airborne" |
|---|---|---|---|
| filter state | 0.70 | 0.03 | 0.80 |
| + memory | **0.96** | **0.91** | **0.98** |

The memory knows when an object slips on the belt, which the filter's state cannot tell at all.
These are the basic states (static, in motion, and how) that the point-cloud plan asked for. They
are read from the reality model's own memory, not computed from a threshold.

## Revising lost tracks: a negative result (v1.1, 23 Sep 2026)

H2 (v1.1) showed the learned model falling from 94 % to 71 % correct under unexpected pushes. Its tight
gate loses a pushed body, and nothing brings the track back.

- **Tried:** a second, variance-inflated gated pass for tracks missing 2+ frames, with the scale
  swept on validation scenes.
- **Result (v1.1, validation scenes; not re-run on v2):** it hurt at every scale (ordinary scenes
  93.7 % -> 76-51 % correct) and did not help under pushes. A track that has missed a few frames is usually one whose body is hidden, and
  letting it take unclaimed observations creates swaps.
- **Kept:** the code was reverted. The finding is recorded as open problem 4.

## v3-actions: pre-registration (19 Nov 2026, before any run)

**What.** v3's recipe (world v1, 20k steps, 3 seeds) with v2-actions' additions: the model reads the
announced impulse, and half the training trajectories are pushed once, every push announced
(`python -m lrn.train --world v1 --actions --train-kicks 0.5 --tag v3_actions_s{seed}`).

**Predictions**, all three seeds:
1. Announced pushes, read by the model (`lrn.actions`): at least 92 % of associations correct, against
   82-83 % for v3 with the impulse applied by the filter.
2. Unannounced pushes stay surprising: at least 99 % flagged.
3. No hedging: in world v1 (`lrn.gate --world v1`), 0.5 s p50 at most 10 % worse than v3's on all
   windows (4.8 mm) and on landings (20 mm). v2-actions lost 23 % at landings.

**Decision.** If 1 to 3 hold, v3-actions becomes the default model. If 1 or 2 fails, the action
input does not work on this recipe. If only 3 fails, v3-actions ships as a variant, like v2-actions,
and hedging stays an open problem.

**Outcome (19 Nov 2026): all three hold, on every seed.**

| check | rule | v3-actions | v3 |
|---|---|---|---|
| announced pushes, read by the model: correct | at least 92 % | **93.4-94.2 %** | 81.8-82.7 % (applied by the filter) |
| announced pushes: median NIS, flagged | | 2.4-2.9, 1-2 % | 3.2-3.8, 8-13 % |
| unannounced pushes flagged | at least 99 % | **99.8-99.9 %** | 99.8 % |
| world v1, 0.5 s p50, all windows | at most 4.8 mm | **4.6 mm** | 4.4 mm |
| world v1, 0.5 s p50, landings | at most 20 mm | **17.7-18.2 mm** | 17.4-18.2 mm |
| world v0, 0.5 s p50, all / landings | | 2.1 / 19.1-19.6 mm | 2.0-2.1 / 18.4-19.9 mm |

Unlike v2-actions, it does not hedge: landings are unchanged. The cost is 0.2 mm on all windows in
world v1 (4.6 against 4.4 mm). Trained 20k steps, about 2.2 h per seed with three in parallel.
**Decision, as fixed above: v3-actions becomes the default model.**

## The impulse hypothesis: pre-registration (19 Nov 2026, before the test scenes)

**Why tracks are lost under pushes.** In H2's pushed scenes, every model loses about 29 % of its
track-frames as *missed*, not as swaps (0.05-0.1 %). A push of 0.5-2 m/s moves the body 8-33 mm away
from its prediction within one frame, far outside the 99 % gate (a few mm). The track never finds its
body again.

**The rule** (`lrn.multi.track(impulse=s)`). After normal association, a track that took its body's
observation on the last frame, finds nothing now, and sees an observation nobody claimed may have
been pushed. The filter adds an unknown velocity change dv ~ N(0, s^2) per axis at this frame to the
prediction (P00 + s^2 dt^2, P01 + s^2 dt, P11 + s^2). The track may take the leftover observation
inside the 99 % gate of this widened prediction, then corrects as usual; the velocity follows from
the gain. A hidden body leaves no observation behind, so this rule does not hand strays to hidden
tracks, the failure of the two earlier recovery rules.

**Explored on validation only** (300 scenes, sim seed 12, noise seed 112, visibility seed 17; v3 and
v3-actions seed 0, noise scale 2):

| s (m/s) | pushed: correct | pushed: swapped | ordinary: correct | ordinary: swapped |
|---|---|---|---|---|
| 0 (today) | 70.8-71.1 % | 0.13-0.25 % | 97.7 % | 0.02-0.03 % |
| 0.25 | 74.6-74.7 % | 0.31-0.52 % | 98.9-99.2 % | 0.05-0.09 % |
| 0.5 | 85.0-85.5 % | 0.34-0.51 % | 99.0-99.3 % | 0.09-0.11 % |
| **1** | **89.1-89.5 %** | 0.46-0.58 % | **99.1-99.5 %** | 0.09-0.15 % |
| 2 | 88.7-89.4 % | 0.59-0.68 % | 98.9-99.2 % | 0.25-0.27 % |

The rule also helps ordinary scenes: it catches the ordinary moments a track falls out of its gate.
Of the tracks still lost under pushes at s = 1, most (230 of 266 on v3-actions) belong to bodies pushed
while hidden. A second stage for those, the same widening for tracks that missed m > 1 frames with
s^2 (m dt)^2, fails: 7-17 % swaps in ordinary and pushed scenes alike. It is the 23 Sep negative
result again; a gate that grows with the gap catches everything. It is not pursued.

**Fixed: s = 1 m/s.** **Predictions** on H2's test scenes (500 scenes, sim seed 2, noise seed 202,
visibility seed 7; the same noise scales as H2), for v3 and v3-actions, every seed:
1. Unannounced pushes: at least 87 % of associations correct (today 70.4-70.7 %).
2. Ordinary scenes: correct not lower than without the rule, swaps at most 0.3 %.
3. `lrn.multi`'s scenes (ordinary): correct not lower than without the rule, swaps at most 0.3 %.

**Decision.** If 1 to 3 hold, the impulse hypothesis becomes part of the association (on by default
in `lrn.multi` and H2, with the old rows kept as an ablation), and open problem 4 is rewritten around
what is left: pushes while hidden. If 1 fails, the rule is recorded as a partial result. If 2 or 3
fails, it stays off by default.

**Outcome (19 Nov 2026): all three hold, on every seed.**

| check | rule | v3, without / with | v3-actions, without / with |
|---|---|---|---|
| pushed scenes: correct | at least 87 % | 70.4-70.7 / **89.2-89.3 %** | 70.5-70.7 / **90.1-90.2 %** |
| pushed scenes: swapped | | 0.05 / 0.25-0.30 % | 0.07-0.10 / 0.22-0.26 % |
| pushed scenes: tracks owned at the end | | 51-52 / 78 % | 52 / 80 % |
| ordinary scenes: correct | not lower | 97.4-97.7 / **99.1-99.2 %** | 97.2-97.6 / **99.2-99.3 %** |
| ordinary scenes: swapped | at most 0.3 % | 0.01-0.03 / **0.05-0.11 %** | 0.02-0.03 / **0.06-0.07 %** |
| ordinary scenes: correct after a gap | | 98.0-98.3 / 97.4-97.7 % | 98.2-98.5 / 97.8-98.1 % |

Prediction 3 adds no evidence of its own: `lrn.multi`'s scenes, seeds and noise scale (2) are the
same as H2's ordinary scenes, so its numbers are the same. Unannounced, v3-actions with the rule
(90 %) comes close to the same model told about every push (93.4-94.2 %, `lrn.actions`). The cost is
a few more swaps (still under 0.3 %) and 0.3-0.7 points fewer correct on the first frame after a
gap. **Decision, as fixed above: the impulse hypothesis is on by default** in `lrn.multi`
(`--impulse 0` turns it off), H2 and the viewer; the published tables keep the rows without it.
What is left of open problem 4: bodies pushed while hidden, which reappear far from their track.

**Correction (19 Nov 2026, same day).** The numbers above came from code with a bug: the mask of
observations already taken was built with `scatter_`, and a track that took nothing wrote False over
observation 0, so two tracks could take the same observation (it also affected the older `recover`
option). Fixed (`multi.taken`, with a regression test), all tables republished. The three
predictions still hold, slightly better: pushed scenes 89.3-89.4 % (v3) and 90.2-90.4 %
(v3-actions) correct, swaps 0.12-0.17 %; ordinary scenes 99.1-99.4 %, swaps 0.01-0.06 %. The rows
without the rule did not use the mask and are unchanged.

## Elimination: pre-registration (19 Nov 2026, before the test scenes)

**The case left.** A body pushed while hidden reappears 6-70 cm from its track (median 24 cm, after
a gap of about 0.7 s; validation, v3-actions). Friction has by then taken most of the push's
velocity back, so the body moves like its track again, only displaced. Two to four tracks are free at
that moment, and any gate wide enough to reach the body reaches them too (the failed second stage).

**The rule** (`lrn.multi.track(eliminate=True, pair=True)`), after the impulse hypothesis, with no
gate:
1. An observation nobody claims (a stray) belongs to a track that holds nothing. Its candidates are
   the tracks free when it first appears.
2. Strays are followed frame to frame (nearest observation within 5 cm of the last position plus the
   last step). A candidate that takes an observation in its normal gate (its own body reappeared) is
   crossed off.
3. When one candidate is left, it takes the stray; its state restarts there (position from the
   observation, velocity unknown, fresh memory).
4. A closed set (as many strays as candidates, two or more lost bodies in one scene) is paired by
   distance between each stray and each track's predicted position.

**Explored on validation only** (same scenes as the impulse hypothesis; seed 0; with the impulse
hypothesis in every row):

| rule | v3, pushed: correct / swaps | v3-actions, pushed: correct / swaps | v3-actions, ordinary: correct / swaps |
|---|---|---|---|
| impulse only | 89.0 / 0.32 % | 89.6 / 0.35 % | 99.4 / 0.03 % |
| + elimination (1-3) | 92.4 / 0.42 % | 93.3 / 0.43 % | 99.7 / 0.01 % |
| + pairing (4) | **94.0 / 0.43 %** | **94.5 / 0.54 %** | **99.7 / 0.01 %** |

v3 in ordinary scenes: 99.1 -> 99.3 %, swaps 0.02 -> 0.07 %. The link distance does not matter (2 to
10 cm: 94.3-94.5 %). Constant velocity gains 2-3 points of correct but its swaps rise from 12 to 15 %:
elimination trusts that a free track is really free, and a weak model's association breaks that.
What stays lost: candidates whose body stays hidden until the end of the scene (never crossed off).

**Fixed: steps 1-4, 5 cm link.** **Predictions** on H2's test scenes (the impulse hypothesis'
protocol), for v3 and v3-actions, every seed:
1. Unannounced pushes: at least 92 % of associations correct (impulse only: 89.3-90.4 %).
2. Unannounced pushes: at most 0.8 % swaps.
3. Ordinary scenes: correct not lower than with the impulse hypothesis alone, swaps at most 0.3 %.

**Decision.** If 1 to 3 hold, elimination is on by default with the impulse hypothesis, and the
tables keep the rows without it. If 1 fails, it is recorded as a partial result. If 2 or 3 fails,
it stays off by default.

**Outcome (19 Nov 2026): all three hold, on every seed.** With the impulse hypothesis in both
columns:

| check | rule | v3: impulse only / + elimination | v3-actions: impulse only / + elimination |
|---|---|---|---|
| pushed scenes: correct | at least 92 % | 89.3-89.4 / **94.4-94.5 %** | 90.2-90.4 / **95.0-95.1 %** |
| pushed scenes: swapped | at most 0.8 % | 0.16 / **0.18-0.24 %** | 0.12-0.17 / **0.16-0.23 %** |
| pushed scenes: tracks owned at the end | | 78 / 91 % | 80 / 92 % |
| ordinary scenes: correct | not lower | 99.1-99.2 / **99.5-99.6 %** | 99.3-99.4 / **99.6 %** |
| ordinary scenes: swapped | at most 0.3 % | 0.01-0.06 / **0.02-0.04 %** | 0.02-0.03 / **0.04-0.09 %** |

Unannounced pushes are now handled better (95 %) than announced ones with association alone
(93.4-94.2 %); with the rules, announced ones reach 97.5-97.7 % (below). **Decision, as fixed above: elimination is on
by default** with the impulse hypothesis (`multi.ELIMINATE`); the tables keep the rows with the
impulse hypothesis only and with neither. What is left: candidates whose body stays hidden until the
end, and weak process models (constant velocity: more swaps).

## The two rules on announced pushes: prediction (20 Nov 2026, before the run)

`lrn.actions` scored announced pushes with association alone, so the README compared unannounced
pushes with the two rules (95.0-95.1 %) against announced pushes without them (93.4-94.2 %). The
harness now also scores every row with both rules. **Prediction:** with the rules, v3-actions told
about every push is right at least 97 % of the time, on every seed. v3 with the push applied by the
filter gains too, but stays below v3-actions. No decision depends on it: it makes the comparison
fair.

**Outcome (20 Nov 2026): it holds.** With both rules, v3-actions told about every push: 97.5-97.7 %
correct (93.4-94.2 % with association alone). v3 with the push applied by the filter: 96.8-97.0 %
(81.8-82.7 %). Not predicted: with announced pushes, the rules raise v3-actions' swaps from 0.1-0.2 %
to 0.5-0.6 %, more than with unannounced ones (0.16-0.23 %); v2-actions reaches 0.9-1.0 %. The rows
with association alone did not change.

## Identify-and-keep gravity: pre-registration (20 Nov 2026, before training and before the test set)

**What the "bounce" windows are.** The gate's "bounce" regime is every window that starts on a support
and is airborne later. On world v1's test set, 83 % of them rise less than 5 mm: they are bodies
sliding off the end of the belt and falling to the floor, not rebounds. 70 % have no flight at all
in their 32-frame history. Their error (v3, 0.5 s) is mostly vertical (24 mm in z, 4 mm across) and
follows gravity: 100 mm for g below 5 m/s^2, 22 mm for g 10-15.

**Gravity is the missing number.** On the same windows in world v0 (validation), v2.1 is 38.7 mm
off; the same network given the true g is 12.0 mm off. Given g = 13 (the prior mean) it is 43.5 mm.

**The memory does not keep it, and longer training segments do not teach it** (validation, world v1,
v3 seed 0). Forecasting through the loop from frame 0 instead of from 32 frames: 33.3 against 33.5 mm,
also for the bodies that flew early (31 mm either way). Two 4k-step pilots, loop segments of 60 frames
(today) against 138 (the whole trajectory, `--loop-seg 138`): 38.7 against 39.0 mm with 32 frames,
40.1 against 41.2 mm through the loop; all windows 6.9 against 6.8 mm. A null result.

**The information is there.** 60 % of bodies are dropped and 15 % thrown, so gravity shows in their
own early flight. Fitting a parabola to each free flight, from observations only (airborne: more
than 5 mm above the known support; a flight is cut at a bounce, where one parabola stops fitting),
gives g with a median error of 0.3 % (p90 1.3 %). On validation, gravity is identified (relative
uncertainty below 5 %) before 64-65 % of the fall windows. World v0, through the loop: v2.1 35.4 mm
on those windows; the g-given network with the identified g 18.3 mm, as with the true g (18.3).
All fall windows, switching to the g-given network only when g is identified: 38.8 -> 25.4 mm.

**The method.** Each body's gravity is identified from its own free flights and kept for the rest
of its track (`lrn/identify.py`). While it is identified, the loop runs a g-given twin of the release
with it; before, the release. No hidden value is read. The twin: v3-actions' recipe with g given
(`python -m lrn.train --world v1 --actions --train-kicks 0.5 --g-given --tag v3_actions_g_s{seed}`,
20k steps, seeds 0-2). It is never given the true g in the hybrid.

**Measured by** `python -m lrn.identify` (new): world v1 test set (2000 trajectories, seed 2, noise
202, the gate's 100k windows with seed 2024), each window forecast 0.5 s ahead from the loop's own
state, the loop running from frame 0 with every frame observed (noise scale 2). By regime, for
v3-actions, the hybrid, and the twin given the true g (a reference row, it reads hidden physics).

**Predictions**, every seed (hybrid of seed s against v3-actions seed s):
1. Fall ("bounce") windows where gravity is identified: hybrid p50 at most 60 % of v3-actions'.
2. All fall windows: hybrid p50 at most 80 % of v3-actions'.
3. No other regime (all, free, landing, belt, rest) worse than v3-actions by more than 5 %.

**Decision.** If 1 to 3 hold, identify-and-keep becomes part of the loop's forecasting (the twin
ships in checkpoints/v3-actions-g/), and open problem 3 is rewritten around what is left: falls
before any flight was seen, and true rebounds (restitution). If 1 fails, the method is recorded as a
negative result. If only 3 fails, it ships as an option.

## Identify-and-keep gravity: outcome (20 Nov 2026)

**Negative, by half a point.** Prediction 1 fails on seed 1; 2 and 3 hold on every seed. By the
rule above the method is recorded as a negative result: the twin does not ship and the loop does not
change. Table: [results_identify.md](results_identify.md).

The twins trained as planned (best step 19,500-20,000, validation score 2.14-2.18 mm against the
release's 2.28). Gravity was identified on 64 % of the test frames (median error 0.35 %, p90 1.7 %)
and before 55 % of the fall windows (4427 of 8030).

| seed | 1. identified falls (bar 60 %) | 2. all falls (bar 80 %) | 3. worst other regime (bar +5 %) |
|---|---|---|---|
| 0 | 29.5 -> 15.6 mm, **53 %** | 32.9 -> 22.7 mm, 69 % | landing +0.8 % |
| 1 | 28.9 -> 17.5 mm, **60.5 %, fails** | 33.0 -> 24.5 mm, 74 % | landing +2.2 % |
| 2 | 31.7 -> 18.0 mm, **57 %** | 35.0 -> 25.2 mm, 72 % | belt +2.0 % |

What the numbers say:
- **Identification is not the limit.** On identified falls the hybrid equals the twin given the true
  g (15.6, 17.5, 18.0 mm against 15.6, 17.5, 17.8). The gap to the bar is the twin itself.
- **The bar was set on world v0**, where the release was worse on these windows (35.4 mm). In world v1
  the release starts lower (29-32 mm) and the twin's floor is the same, so the ratio is tighter.
- **Free flight gains too** (not predicted): 11.1-12.9 -> 7.2-8.5 mm, 29-38 % lower. All windows:
  4.4-4.5 -> 4.3-4.4 mm.
- **What is left:** falls with no flight seen before (45 %), 40 mm with or without the hybrid. Given
  the true g the twin is 8-9 mm there: gravity is still the whole gap, and only a prior over g (or
  watching other bodies in the same scene, which share it) can close it.

The twins stay in `out/models/` and `lrn.identify` reads them there. Shipping identify-and-keep would
need a new pre-registration; this one is spent.

## v4, a twin of the conveyor: pre-registration (30 Nov 2026, before the test day is scored)

**The question.** The team's best conveyor predictor is its ContactSwitchReal (PhI_iMODE): an
analytic contact law (gravity, restitution, Coulomb friction toward the belt, rolling resistance) with
a learned residual, about 86k parameters, trained on the team's 2 Sep release. On the team's own
benchmark it is 3.4 cm off at 1 s (window mean), against 6.5 cm for constant velocity. v3 ties
constant velocity on real balls. What would reach or beat the team's model?

**The benchmark** (`python -m lrn.conveyor`, new). The team's release is on servers this Mac cannot
reach, so the benchmark is built from our own copies of the takes of 16, 17, 22 and 23 Sep (the same
recording days; ball and egg takes, `lrn.tracklets`' tracks of raw centroids, 30 fps). The rig per
take comes from the team's recording registry (`demo_benchmark`): the belt state is the motor's run
bit (takes whose belt changed state are left out), the object its label; the channel between the
rails is the day's median detection, every take re-centred on it. Measured on the training day only:
the centroid's offset above a ball's centre (6 mm), the running belt's speed (0.193 m/s).
Protocol, the team's NEXUS benchmark: an anchor at every second observation with 0.3 s of track
behind and 1 s ahead; a 3 s forecast; ADE@H the mean error over the observations within H, scored
when one falls in [0.8 H, H]; the mean over windows. Split: E4's, fixed in September. Balls train on
22 Sep (31 tracks), validate on 16 Sep (17 tracks, 1,891 windows), test on 23 Sep (54 tracks, 2,666
windows); eggs train on 16 Sep, validate on 17 Sep, test on 23 Sep.

**The team's model runs unchanged**: its three published checkpoints (`real_B_damping_s{0,1,2}.pt`,
averaged), wrapped as the team's benchmark wraps it (its own 0.2 m/s belt, residual faded after 1 s,
history at 60 Hz from past observations, the team's 4-observation velocity). Eggs are outside its
schema (it is given the yellow ball, as the team does).

**Validation so far** (16 Sep balls, 17 Sep eggs; ADE, mean over windows, cm):

| | balls 0.5 s | 1 s | 2 s | 3 s | eggs 1 s | eggs 3 s |
|---|---|---|---|---|---|---|
| constant velocity (4 observations) | 1.22 | 2.80 | 6.68 | 11.80 | 7.26 | 26.18 |
| Kalman constant velocity | 1.20 | 2.75 | 6.58 | 11.66 | | |
| v3 | 1.41 | 2.79 | 6.33 | 10.87 | | |
| v3-actions | 1.57 | 2.90 | 6.32 | 10.63 | | |
| team's model | 1.18 | 2.28 | 4.81 | 7.67 | 5.82 | 19.06 |
| **the simulator fitted to the rig** | 1.17 | **2.13** | **4.30** | **6.53** | **3.84** | **8.64** |

"The simulator fitted to the rig" (`RigPhysics`) is world v1's sphere physics rolled from the anchor's
state (the observation, the team's velocity; on the belt, rolling without slip), with four numbers
fitted on the training day by random search (balls: mu 0.27, rolling resistance 0.0126, restitution
0.73, rails 4 mm wider than detected). The team measured 0.013 for the rolling resistance on its own
data. The team's model and the fitted simulator are both ahead of constant velocity at 1 s (take
bootstrap intervals of the difference [-0.75, -0.28] and [-1.03, -0.30] cm).

So knowing the rig's physics is most of it, and v3 does not: it learned a generic world (g 1-25,
rails 0.1-0.35 m apart, belts 0-0.8 m/s) and was trained to 0.5 s.

**v4** (`lrn.conveyor.train_v4`; the name was used in September for a co-trained candidate that was
not promoted, above, and passes to this model): v3-actions' recipe trained in a twin of the conveyor instead of
world v1. Every scene is a ball (radius 3-4 cm) between rails 0.085-0.11 m from the centre line,
belt stopped (half) or running at 0.16-0.23 m/s, mu 0.1-0.8 and rolling resistance 0.004-0.04
(log-uniform), restitution 0.3-0.9, g 9.81; launched rolled by hand (half), dropped or placed.
The model reads the physics (g, belt speed, mu, e, crr; on real takes: 9.81, the measured belt
speed or 0 when the motor is off, and the fitted rig values). The rig's sensor model (30 fps,
4 mm drift, R 10 mm). Training horizon 1 s (60 steps) instead of 0.5 s. 20k steps, seeds 0-2. Balls
only (the simulator has no egg).

**Predictions** (test day, balls, 23 Sep; every v4 seed, its noise scale tuned on the training day;
intervals: take bootstrap of the difference in mean ADE):
1. The fitted simulator beats the team's model at 1 s and 3 s (intervals below zero).
2. v4 beats the team's model at 1 s and at 3 s (intervals below zero).
3. v4 is within 5 % of the fitted simulator at 1 s or better.

**Decision.** If 2 and 3 hold, v4 becomes the conveyor model (in checkpoints/v4/), with the twin and
the benchmark. If 2 fails, v4 is not promoted and the fitted simulator is what we show against
the team's model. If only 3 fails, v4 ships as an option beside the fitted simulator, and the next
step is the fine-tune on real tracks (E6's anchored recipe). The test day is scored once, after
training, for every arm at the same time.

**Addendum (30 Nov 2026, the same day, still before the test day is scored): the anchored arm.**
E6's recipe is ready, so it joins the single test run instead of waiting for prediction 3. v4
anchored (`lrn.conveyor.finetune_v4`): each v4 seed fine-tuned on the training day's real ball
tracks (22 Sep, observations only), the twin's simulated observations mixed in at equal weight,
2,000 steps at lr 1e-4, the best state kept by the validation day's ADE at 1 s.
4. v4 anchored beats v4 at 1 s (every seed; interval below zero).
If 4 holds and v4 anchored meets 2 and 3, the anchored version is the one that ships as v4.

**Second addendum (30 Nov 2026, before v4wide is trained and before the release's test split is
scored): the team's own benchmark.** A full copy of the team's Sept 2 release (305 segments, its
split labels, sphere-fit centres) sits in PhI_iMODE's git history (branch `anamika`,
`ball_markers/diff/exports/data_withomega.npz`), so `lrn.conveyor bench --source release` runs the
team's NEXUS benchmark on its own windows. It reproduces their published test rows: 840 windows in
23 segments, hold 7.89 / 19.35 cm at 1 / 3 s (theirs 7.89 / 19.34), constant velocity 6.49 / 25.67
(6.49 / 25.70), the team's model 3.40 / 11.09 (3.41 / 11.18; it reads the release's quality channel,
and the radius is the object's fitted one, theirs a per-clip fit we do not have).

On the release's validation split (balls, 914 windows) the team's model, trained on this release, is
ahead: 2.74 / 9.63 cm at 1 / 3 s, the fitted simulator 3.25 / 10.36, constant velocity 4.98 / 20.59,
v3 3.79 / 15.93. v4 is out of range there: the Sept 2 rig's rails sit at +-0.139 m, the twin's at
0.085-0.11. So the fair test is a v4 that has seen this rig the way the team's model has.

**v4wide**: v4's recipe with the twin's rails at 0.085-0.16 m (`WIDE`), seeds 0-2, then anchored on
the release's training split (balls; `finetune_v4(source="release", init="v4wide_twin",
tag="v4wide_anchored")`, early stopping on the release's validation split). Scored once on the
release's test split (balls), against the team's model on the same windows.
5. v4wide anchored beats the team's model at 1 s (every seed; interval below zero).
6. v4wide anchored is within 10 % of the team's model at 3 s, or better (every seed).
7. The team's model beats the fitted simulator at 1 s (as on validation).
If 5 and 6 hold, LeRealityNet matches or beats the team's best model on the team's own benchmark,
and that is the result we bring to the team. If 5 fails, the claim stays with our rig days.

## v4, a twin of the conveyor: outcome (30 Nov 2026)

**v4 is not promoted.** Predictions 1-3 fail, 4 holds. By the rule above, the fitted simulator is
what we show against the team's model; `checkpoints/` is unchanged and the v4 checkpoints stay in
`out/models/`. Table: [results_conveyor_balls_test.md](results_conveyor_balls_test.md) (23 Sep
balls, 54 tracks, 2,666 windows, scored once).

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| constant velocity | 1.19 | 2.86 | 7.39 | 13.43 |
| v3 | 1.21 | 2.54 | 5.99 | 10.42 |
| team's model | **1.07** | **2.16** | 4.77 | 7.31 |
| fitted simulator | 1.39 | 2.24 | **4.22** | **6.12** |
| v4 (seeds 0-2) | 2.32-3.29 | 3.54-4.69 | 5.64-7.01 | 7.50-9.18 |
| v4 anchored (seeds 0-2) | 1.23-1.83 | 2.22-2.94 | 4.41-5.10 | 6.42-7.20 |

1. Fitted simulator against the team's model: a tie at 1 s ([-0.10, +0.30] cm), better at 3 s
   ([-2.19, -0.08]). **Fails** (needs both).
2. v4 against the team's model: v4 alone is 1.4-2.5 cm worse at 1 s. **Fails.** The best anchored seed (1)
   ties the team's model at 1 s ([-0.13, +0.27]) and at 3 s ([-2.15, +0.50]); seeds 0 and 2 are worse at 1 s.
3. v4 within 5 % of the fitted simulator at 1 s: v4 is 58-109 % worse. **Fails.**
4. v4 anchored beats v4 at 1 s, every seed: 3.54-4.69 -> 2.22-2.94. **Holds.**

What the numbers say:
- **v4 alone is wrong at the start, not later.** At 0.5 s it is twice the others' error; by 3 s two
  seeds are level with the team's model (7.50, 7.63 against 7.31). The twin's dynamics are close; its reading
  of real observations (the sensor model) is not. The fine-tune on real tracks fixes most of the
  start (0.5 s: 2.3-3.3 -> 1.2-1.8).
- **Seeds disagree** (anchored, 1 s: 2.22, 2.45, 2.94). Early stopping on 17 validation tracks picks
  noisy states; seed 1 alone reaches the team's model.
- **The team's model leads up to 1 s, the fitted simulator from 2 s.** Four fitted numbers beat a
  trained residual at long range on a day neither saw; the residual earns its keep at short range.
- **v3 beats constant velocity on this day** (2.54 against 2.86 at 1 s, interval below zero), not
  on validation.

The release arm (v4wide, predictions 5-7) is unaffected: it was trained and is scored separately.

## Eggs on the conveyor: pre-registration (30 Nov 2026, before the eggs' test day is scored)

The conveyor benchmark's eggs (train 16 Sep, validate 17 Sep, test 23 Sep) have not been scored on
their test day. The team's model has no egg in its schema (it is given the yellow ball, as the team
does); the fitted simulator treats an egg as a sphere of the egg's mean semi-axis, its four numbers
fitted on 16 Sep (mu 0.39, rolling resistance 0.060, restitution 0.87, rails -6.8 mm). v4 is balls
only and does not run.

Validation (17 Sep eggs; ADE, mean over windows, cm):

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| constant velocity | 3.48 | 7.26 | 16.14 | 26.18 |
| Kalman constant velocity | 3.57 | 6.82 | 14.58 | 23.49 |
| v3 | 4.05 | 6.59 | 11.95 | 16.99 |
| team's model | 3.02 | 5.82 | 11.85 | 19.06 |
| fitted simulator | **2.32** | **3.84** | **6.39** | **8.64** |

**Predictions** (23 Sep eggs, scored once, intervals: take bootstrap of the difference in mean ADE):
1. The fitted simulator beats the team's model at 1 s and at 3 s (intervals below zero).
2. The fitted simulator beats v3 at 1 s and at 3 s (intervals below zero).
If both hold, the fitted simulator is the conveyor reference for eggs and the gap to the team's model
is reported as a shape result (a contact law fitted to the object beats a learned residual given the
wrong object). If 1 fails, the validation gap was the day, not the object.

## Eggs on the conveyor: outcome (30 Nov 2026)

**Prediction 1 fails by 0.02 cm at 1 s; 2 holds.** Table:
[results_conveyor_eggs_test.md](results_conveyor_eggs_test.md) (23 Sep eggs, 34 tracks, 2,358
windows, scored once).

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| constant velocity | 2.72 | 5.50 | 11.90 | 19.72 |
| Kalman constant velocity | 2.68 | 4.95 | 10.46 | 17.57 |
| v3 | 3.58 | 5.62 | 10.63 | 17.06 |
| team's model | **2.36** | 4.13 | 7.69 | 11.58 |
| fitted simulator | 2.73 | **3.64** | **4.95** | **6.10** |

1. Fitted simulator against the team's model: [-1.07, +0.02] cm at 1 s, [-7.63, -3.77] at 3 s. **Fails** (the
   1 s interval touches zero).
2. Fitted simulator against v3: [-2.59, -1.44] at 1 s, [-13.24, -9.02] at 3 s. **Holds.**

By the rule above, the claim is not "the object": at 1 s the two tie. At 3 s the fitted simulator has
half the team's model's error on eggs, as on balls (6.12 against 7.31) but by more. As on balls, the team's model
leads at 0.5 s.

## v5, physics plus a residual: pre-registration (30 Nov 2026, before any v5 run and before the release's test split is scored)

**Where the team's model gets its edge** (PhI_iMODE, `contact_switch/real/`). A
hand-written simulator in torch (gravity, restitution and the Coulomb impulse at a bounce, the same
friction law on the belt every frame, rolling resistance), with a residual: an MLP reads the last 16
frames, the object and the belt flag, and adds a bounded acceleration (+-2 m/s^2) at every step. It
is trained end to end through the simulator on about 4,000 real one-second windows, the loss being
the benchmark's own error. Physics alone is 3.12 cm at 1 s on the JEPA comparison's 535 test
windows; with the residual, 2.38. It starts at the observed position, has no rails in the published
checkpoints, no memory, and one belt speed, 0.2 m/s x the run flag, for every take.

**What we have that it lacks.** World v1's sphere physics with the rails, fitted to the rig (on our
rig days it ties the team's model at 1 s and beats it at 3 s, balls and eggs, above). Started at the
observation instead of snapped onto the belt and inside the rails (`rig_physics_obs`), it improves at
short range: 16 Sep balls validation 1.17 -> 0.95 cm at 0.5 s, 2.13 -> 2.02 at 1 s (the team's model 1.18, 2.28).
And the belt speed is not one number: per take, the median speed of a ball riding the belt ranges
0.11-0.29 m/s on 23 Sep (day medians 0.18-0.195; part of the spread is the ball rolling on the belt).

**v5** (`lrn.residual`, new): the team's recipe on our physics, on the team's own data.
- Physics: a torch port of `RigPhysics` (sphere between rails: gravity, restitution, Coulomb friction
  with spin toward the belt, rolling resistance), observed start, rolling spin when on the belt. Its
  numbers per object (mu, crr, e, rail offset) start from `fit_rig` on the training split and are
  trained with the rest.
- Belt speed, per window and causal: the median x-speed of the track's own frames riding the belt
  (the filters of `belt_speed`) up to the anchor, shrunk toward the training split's value with a
  weight of 10 frames; 0 when the belt is stopped.
- Residual: the team's form and size (16-frame history encoder, hidden 128, per-step acceleration
  bounded +-2 m/s^2, last layer zero at the start, faded after the training horizon), with the belt
  speed estimate as an extra input. About 80k parameters, against its 86k.
- Data and training: the team's Sept 2 release, training split, balls and eggs (one-hot object);
  loss 0.5 (ADE 1 s + ADE 3 s) per window, as `fit_rig`; Adam 1e-3, cosine, batch 128, up to 60
  epochs, the best epoch on the release's validation split. Seeds 0-2.
- Ablation `v5_fixedbelt`: the same, the belt speed fixed at the training split's value.

**The release's test split is scored once, every arm together**, after v5 is trained: v4wide
(predictions 5-7, second addendum), v5, v5_fixedbelt, the team's model, the fitted simulator with
both starts, constant velocity. This defers the v4wide scoring; it is still scored once.

**Predictions** (release test split, balls, 557 windows, 28 segments; every seed; intervals: segment
bootstrap of the difference in mean ADE):
8. v5 beats the team's model at 1 s (interval below zero).
9. v5 beats the team's model at 3 s (interval below zero).
10. v5 beats the fitted simulator with the observed start at 1 s: the residual adds.
11. v5 beats v5_fixedbelt at 1 s on the moving-belt windows: the per-take belt speed helps.
12. Over the moving-belt segments, the gain of v5 over the team's model at 1 s grows with the distance
    of the segment's belt speed estimate from 0.2 m/s (Spearman correlation above zero; descriptive,
    about 14 segments).
Eggs (release test, 282 windows) are reported beside, without a prediction: the team's model sees them
as the yellow ball.

**Decision.** If 8 and 9 hold, v5 is the conveyor model (in checkpoints/v5/) and the result we bring
to the team: same data, same size, same loss, our physics. If 9 holds and 8 fails, v5 ships as the
long-range model beside the team's. If 8 and 9 fail, the claim stays with our rig days (the fitted
simulator at 3 s). If 11 fails, the belt estimate is dropped from v5. When the servers are
reachable, the takes of 24-25 Sep and October are a second test, pre-registered separately.

**Addendum (30 Nov 2026, before the release's test split is scored): v5s, the anchor's state
corrected.** v5 trained as registered (seeds 0-2, best epochs 25-49). On the release's validation
split (balls, 914 windows; ADE at 0.5 / 1 / 3 s, cm): the team's model 1.57 / 2.74 / 9.63, the fitted
simulator with the observed start 1.76 / 3.23 / 10.38, v5 1.51-1.53 / 2.71-2.72 / 8.22-8.28,
v5_fixedbelt 1.51-1.54 / 2.69-2.71 / 7.76-7.83. At 1 s v5 ties the team's model. Validation-only
variants (fixed belt, 2 seeds each): the team's 1 s loss, no better (2.63, 3.02 at 1 s); a residual
twice as wide (hidden 256), 2.66-2.71; **a correction of the anchor's state** (the JEPA comparator
corrects it; a bounded acceleration needs time to undo a wrong start velocity): from the encoded
history, a shift of the start position (+-1 cm) and velocity (+-0.3 m/s), zero at the start of
training. With it, 1.38-1.39 / 2.49-2.56 / 7.49-7.70, intervals against the team's model at 1 s
[-0.43, -0.08] to [-0.36, +0.02], at 3 s all below zero. These were chosen on the validation split
the runs also stop on, so the test decides.

**v5s**: v5 with the start correction, the belt fixed at the training split's value, hidden 256
(`python -m lrn.residual train --fixed-belt --start-corr --hidden 256`), seeds 0-2, trained fresh. It
joins the single scoring of the release's test split.
13. v5s beats the team's model at 1 s (every seed; interval below zero).
14. v5s beats the team's model at 3 s (every seed; interval below zero).
15. v5s beats v5 at 1 s (every seed).
If 13 and 14 hold, v5s is the conveyor model in v5's place in the decision above.

## The team's release: outcome (1 Dec 2026)

**v5s wins, and moves to its own branch** (decision below). Predictions 13 and 14 hold: on the team's own benchmark, the release's
test split, v5s beats the team's model at 1 s and at 3 s, every seed. It is in checkpoints/v5/ (on the branch)
(`v5s_s0-2`). Scored once, every arm together, as registered. Table:
[results_conveyor_release_balls_test.md](results_conveyor_release_balls_test.md) (balls, 557
windows; 17 of the split's 28 segments are long enough for a window).

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| constant velocity | 3.04 | 5.94 | 14.08 | 23.92 |
| team's model | 1.62 | 2.50 | 4.80 | 8.11 |
| fitted simulator | 1.91 | 3.23 | 5.95 | 8.83 |
| fitted simulator, observed start | 1.85 | 3.19 | 5.94 | 8.83 |
| v4wide (seeds 0-2) | 1.77-1.89 | 2.84-2.98 | 4.68-4.85 | 6.46-6.67 |
| v4wide anchored | 1.51-1.65 | 2.46-2.74 | 4.21-4.56 | 5.53-6.19 |
| v5 | 1.50-1.53 | 2.36-2.38 | 4.02-4.20 | 5.78-6.03 |
| v5_fixedbelt | 1.51-1.53 | 2.36-2.38 | 3.90-4.09 | 5.48-5.76 |
| **v5s** | **1.34-1.35** | **2.24-2.25** | **3.78-3.87** | **5.26-5.44** |

Intervals are of the difference in mean ADE, segments resampled, per seed.
5. v4wide anchored beats the team's model at 1 s: [-0.26, +0.48], [-0.14, +0.75], [-0.37, +0.48]. **Fails.**
6. v4wide anchored within 10 % of the team's model at 3 s: 5.53-6.19 against 8.11, better. **Holds.**
7. The team's model beats the fitted simulator at 1 s: [-1.16, -0.31]. **Holds.**
8. v5 beats the team's model at 1 s: [-0.26, +0.01], [-0.27, +0.01], [-0.25, +0.06]. **Fails**, just.
9. v5 beats the team's model at 3 s: [-3.71, -1.07], [-3.54, -0.94], [-3.32, -0.90]. **Holds.**
10. v5 beats the fitted simulator (observed start) at 1 s: [-1.23, -0.38] to [-1.26, -0.30]. **Holds.**
11. v5 beats v5_fixedbelt at 1 s, moving belt: [-0.00, +0.09], [-0.03, +0.08], [-0.01, +0.09]. **Fails.**
12. Gain over the team's model against the belt estimate's distance from 0.2 m/s: Spearman -0.60 over the 9
    moving segments with windows; the estimates are all within 2.6 cm/s of 0.2 m/s. Not as predicted;
    on this release the belt barely varies, so there is little to find.
13. v5s beats the team's model at 1 s: [-0.42, -0.07], [-0.41, -0.05], [-0.40, -0.06]. **Holds.**
14. v5s beats the team's model at 3 s: [-4.20, -0.67], [-4.45, -1.03], [-4.36, -0.79]. **Holds.**
15. v5s beats v5 at 1 s: [-0.23, -0.01], [-0.20, +0.00], [-0.20, -0.07]. **Fails** (seed 1 touches zero).

**Decisions, as registered.** v5s takes v5's place as the conveyor model. 11 fails, so the belt
estimate is dropped: v5s already uses one belt speed. The v4 line stops here: v4wide anchored is
level with the team's model at 1 s and better at 3 s, but v5s beats it at both and trains in under an hour on a laptop CPU (v4wide: hours).

What the numbers say:
- **The start correction is the gain at short range.** v5 ties the team's model at 1 s; with the correction,
  0.5 s drops 1.51 -> 1.34 and 1 s 2.37 -> 2.24. The team's model starts at the observed position and
  velocity; so did v5. A bounded acceleration cannot undo a wrong start velocity fast enough.
- **Our physics plus training is the gain at long range.** Every trained arm on the fitted rig
  (v4wide, v5, v5s) beats the team's model at 3 s by 1.4-2.9 cm (v5s: 33-35 %); the fitted simulator alone
  does not (8.83 against 8.11).
- **Not the same size.** v5s has 262k parameters, the team's model 86k. On validation the wider
  residual alone did not help (2.66-2.71 at 1 s, against 2.69-2.71), so the gain is the correction,
  but the test did not check that. Afterwards, on validation only (1 Dec): v5s at hidden 128 (82k
  parameters, the team's size), seeds 0-2, 2.53-2.56 / 7.49-7.70 cm at 1 / 3 s, against 2.49-2.54 /
  7.55-7.63 at hidden 256 and the team's 2.74 / 9.63. Size is not the gain. It is ready for the
  second test (`out/models/v5s_h128_s*`), not shipped.
- **Eggs** (beside, no prediction; [results_conveyor_release_eggs_test.md](results_conveyor_release_eggs_test.md),
  282 windows, only 6 segments): the team's model 5.17 / 16.27 cm at 1 / 3 s, the fitted simulator with the
  observed start 4.34 / 9.36, v5s 4.00-4.02 / 8.69-8.74; v5s against the team's model [-1.73, -0.71] at 1 s,
  [-12.26, -5.17] at 3 s (seed 0). The team's model sees an egg as the yellow ball.
- **These numbers for the team's model are ours.** We run its published checkpoint on the release's windows;
  it reproduces the team's published test rows within 0.1 cm (second addendum, above).

**Decision (1 Dec 2026, after the outcome): v5 leaves `main`.** A reality model here learns the
forces itself; v5 writes them by hand (gravity, bounce, friction, rolling, rails) and learns only a
correction. It breaks the project's principle, whatever it scores. v5 and v5s, their code
(lrn/residual.py), checkpoints and test live on the branch `experiment/v5-physics-residual`, shown
as an experiment: what hand-written physics buys on a real conveyor. The record above stays. What
`main` takes from it: the learned twin (v4wide) is level with the team's model at 1 s and better at
3 s on the team's benchmark; the gap left at 1 s is the start state, which a learned model can
correct too.

## v4wide with a learned start: pre-registration (1 Dec 2026, before any run)

**Why.** On the team's release, the learned twin (v4wide anchored) ties the team's model at 1 s and
beats it at 3 s. v5's experiment showed where the 1 s gap was: the state the forecast starts from.
v5 tied the team's model at 1 s; a learned correction of its start position and velocity (v5s) took
it from 2.37 to 2.24 cm. v4wide starts from its Kalman filter's state at the anchor, which lags a
real track in the same way. A correction learned from observations keeps the principle: the forces
stay those v4wide learned, and nothing is written by hand.

**v4wide_start** (`lrn.conveyor`, new): v4wide anchored (seeds 0-2, frozen), its loop noise the one
the benchmark chose on the training split (q_scale 8, 4, 4), plus a start head.
- Head: an MLP (hidden 128) reads, at the anchor, the model's memory (64 numbers), the filter's
  velocity and its position and velocity standard deviations, and the last 16 frames of the filter's
  history relative to its position. It shifts the start position by up to +-1 cm (0.01 tanh) and
  the velocity by up to +-0.3 m/s (0.3 tanh), as v5s. Its last layer is zero at the start, so it
  starts as v4wide anchored.
- Training: the head only, end to end through v4wide's 3 s rollout (the loop with no observations,
  as the benchmark runs it), on the release's training split (balls). Loss 0.5 (ADE 1 s + ADE 3 s)
  per window, as v5. Adam 1e-3, cosine, batch 128, up to 60 epochs, patience 12, the best epoch on
  the release's validation split (balls). Seed k on v4wide_anchored_s{k}.
- Validation numbers are reported in an addendum before the test is scored.

**The test, and its weakness.** The release's test split (balls, 557 windows), scored once. It is a
second look: it already decided v5, the idea comes from what it showed, and v4wide's own numbers
there are known. So it can reject the idea, but only confirm it weakly. The clean test is the new
takes (24-25 Sep, October) when the servers are reachable, with v4 anchored on our days and the same
head, registered separately.

**Predictions** (every seed; intervals: segment bootstrap of the difference in mean ADE):
16. v4wide_start beats v4wide anchored at 1 s (interval below zero): the start correction helps.
17. v4wide_start beats the team's model at 1 s (interval below zero).
18. v4wide_start beats the team's model at 3 s (interval below zero).
19. v4wide_start is within 5 % of v5s at 1 s or better (mean ADE, at most 2.36 cm): the learned line
    matches the hand-written one.

**Decision.** If 16 and 17 hold, v4wide_start is main's conveyor model (in `checkpoints/`, the
data caveat noted) and our claim on the team's benchmark, marked "second look" until the new takes
confirm it. If 16 fails, the start correction is dropped from main. 18 and 19 are reported either way.

**Addendum (1 Dec 2026, before the test is scored): validation.** Trained as registered (14-15 min a
seed; best epochs 32, 44, 33). On the release's validation split (balls, 914 windows; ADE at 0.5 / 1
/ 3 s, cm): the team's model 1.57 / 2.74 / 9.63, v4wide anchored 1.52-1.62 / 2.78-2.98 / 9.03-9.82,
v4wide_start 1.50-1.52 / 2.67-2.68 / 8.52-8.69. The correction helps every seed, most at 3 s, but
less than it helped v5 (v5s 2.49-2.54 at 1 s). Against v4wide anchored at 1 s: [-0.37, +0.06],
[-0.53, -0.08], [-0.21, +0.05]; against the team's model at 1 s: [-0.25, +0.13], [-0.30, +0.14],
[-0.21, +0.08]; at 3 s, all below zero. Read as a dry run, 16, 17 and 19 would fail and 18 hold.
Nothing is changed: the test is scored as registered.

## v4wide with a learned start: outcome (1 Dec 2026)

**All four predictions fail; the start correction is dropped from main.** The release's test split
(balls, 557 windows), scored once: [results_conveyor_release_balls_test_start.md](results_conveyor_release_balls_test_start.md).

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| constant velocity | 3.04 | 5.94 | 14.08 | 23.92 |
| team's model | 1.62 | 2.50 | 4.80 | 8.11 |
| fitted simulator | 1.91 | 3.23 | 5.95 | 8.83 |
| v4wide anchored | 1.51-1.65 | 2.46-2.74 | 4.21-4.56 | 5.53-6.19 |
| v4wide_start | 1.47-1.54 | 2.38-2.46 | 4.06-4.14 | 5.51-5.70 |
| v5s (the experiment, for reference) | 1.34-1.35 | 2.24-2.25 | 3.78-3.87 | 5.26-5.44 |

16. v4wide_start beats v4wide anchored at 1 s: [-0.37, +0.11], [-0.59, -0.11], [-0.35, +0.12].
    **Fails** (one seed of three).
17. v4wide_start beats the team's model at 1 s: [-0.23, +0.23], [-0.34, +0.33], [-0.41, +0.24]. **Fails**: a tie.
18. v4wide_start beats the team's model at 3 s: [-4.05, -0.14], [-4.42, -0.09], [-4.50, +0.11]. **Fails**, by
    seed 2.
19. Within 5 % of v5s at 1 s (at most 2.36 cm): 2.38-2.46. **Fails.**

What the numbers say:
- **The correction moves every seed the right way, but not far.** 1 s: 2.46-2.74 -> 2.38-2.46; it
  also makes the seeds agree (seed 1 gains most, 2.74 -> 2.43). In v5 the same head gained 0.11-0.14 cm
  at 1 s, intervals at or below zero on every seed; here 0.08-0.31 cm, two intervals across zero.
- **Why less here.** v5 started from the last observation with a least-squares velocity, a crude
  start a correction can improve. v4wide starts from its Kalman filter, which already weighs the
  recent observations against its own forecast; part of what the head could learn, the filter
  already does.
- **What remains of the gap to v5s** (0.14-0.22 cm at 1 s, 0.2-0.4 cm at 3 s) is the dynamics, not
  the start: v4wide's learned forces on a rig it saw only through 4,300 real windows, against
  hand-written ones fitted to it.

**Decision, as registered.** 16 fails: the start correction is not part of main's model. lrn.start
stays as the record of this negative result (as `lrn.identify`); no checkpoint is shipped. Main's
claim on the team's benchmark stays v4wide anchored's, registered and scored once (predictions 5-7):
level with the team's model at 1 s, better at 3 s.

## v4wide fine-tuned end to end: pre-registration (1 Dec 2026, before any run)

**Why.** With a learned start, v4wide still trails v5s by 0.14-0.22 cm at 1 s: the gap is the
dynamics. v4wide's forces were learned in the twin, then anchored on real tracks with the loop's own
one-step loss (`finetune_v4`). They were never trained on what the benchmark asks: where the body is
up to 3 s later with no observations. v5's residual was. So: train all of v4wide's weights on that.
Nothing is written by hand; the forces stay learned.

**v4wide_e2e** (`lrn.start`, extended): v4wide anchored (seeds 0-2), every weight trained, its loop
noise the one the benchmark chose on the training split (as v4wide_start).
- Loss: 0.5 (ADE 1 s + ADE 3 s) per window through the 3 s rollout, as v4wide_start. Gradients flow
  through the rollout only; the loop's state at each anchor is rebuilt with the current weights at
  the start of every epoch (6 s), with no gradient through the filtering before the anchor.
- Adam 1e-4 (the anchored fine-tune's rate: the weights start from a trained model), cosine, batch
  128, up to 60 epochs, patience 12, the best epoch on the validation split. No start head.
- Release: the release's training split (balls), validation split for early stopping.
- **v4_e2e**, the same recipe on our rig: v4 anchored (seeds 0-2) on our 22 Sep balls, validation
  16 Sep. This is the arm the clean test can score.
- Validation numbers of both are reported in an addendum before any test is scored.

**Tests.**
- The release's test split (balls, 557 windows), scored once. A fourth look at it, after v5, v4wide
  and v4wide_start: it can reject, it confirms weakly.
- The clean test: our new takes (24-25 Sep, October; balls), when the servers are reachable, scored
  once with v4_e2e, v4 anchored, the team's model and the fitted simulator.

**Predictions** (every seed; intervals: segment bootstrap of the difference in mean ADE):
On the release's test split:
20. v4wide_e2e beats v4wide anchored at 1 s (interval below zero).
21. v4wide_e2e beats the team's model at 1 s (interval below zero).
22. v4wide_e2e beats the team's model at 3 s (interval below zero).
On the new takes:
23. v4_e2e beats v4 anchored at 1 s (interval below zero).
24. v4_e2e beats the team's model at 1 s (interval below zero).
25. v4_e2e beats the team's model at 3 s (interval below zero).

**Decision.** If 20 and 21 hold, v4wide_e2e is main's conveyor model on the release, marked "fourth
look" until 23-25 are scored. If 20 fails, the end-to-end fine-tune is dropped from main (the new
takes are still scored with v4_e2e, to settle it on a clean test). If 23 and 24 hold on the new
takes, v4_e2e is main's conveyor model for our rig, in `checkpoints/`.

**Addendum (1 Dec 2026, before any test is scored): validation.** Trained as registered (release
14-27 min a seed, our rig 6-9 min). The best epoch includes the start (epoch -1, no change), as the
code had it before the runs: release seed 0 never beat its start in 12 epochs, so v4wide_e2e_s0 *is*
v4wide_anchored_s0, and prediction 20 (every seed) cannot hold on the test. ADE at 0.5 / 1 / 3 s, cm:

| | release validation (914 windows) | our 16 Sep (validation) |
|---|---|---|
| team's model | 1.57 / 2.74 / 9.63 | 1.18 / 2.28 / 7.67 |
| fitted simulator | 1.81 / 3.25 / 10.36 | 1.17 / 2.13 / 6.53 |
| anchored (v4wide / v4) | 1.52-1.62 / 2.78-2.98 / 9.03-9.82 | 1.29-1.50 / 2.37-2.64 / 6.32-7.64 |
| e2e (v4wide / v4) | 1.49-1.61 / 2.72-2.84 / 8.19-9.03 | 1.22-1.33 / 2.12-2.32 / 6.18-6.59 |

Against the team's model: release, 1 s [-0.03, +0.22], [-0.23, +0.42], [-0.27, +0.25], 3 s
[-1.29, +0.15], [-2.34, -0.40], [-2.71, -0.27]; our rig, 1 s [-0.21, +0.08], [-0.33, -0.00],
[-0.20, +0.25], 3 s all below zero. Read as a dry run: 20, 21 and 22 would fail; on the new takes
23 and 25 would hold and 24 fail. On our rig the fine-tune does most: every seed gains 0.14-0.32 cm
at 1 s and reaches the fitted simulator (2.13). Nothing is changed: the tests are scored as registered.

## v4wide fine-tuned end to end: outcome on the release (1 Dec 2026)

**20, 21 and 22 fail; on the release, the end-to-end fine-tune is dropped from main.** The release's
test split (balls, 557 windows), scored once, a fourth look:
[results_conveyor_release_balls_test_e2e.md](results_conveyor_release_balls_test_e2e.md). 23-25
wait for the new takes.

| | 0.5 s | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| team's model | 1.62 | 2.50 | 4.80 | 8.11 |
| fitted simulator | 1.91 | 3.23 | 5.95 | 8.83 |
| v4wide anchored | 1.51-1.65 | 2.46-2.74 | 4.21-4.56 | 5.53-6.19 |
| v4wide_e2e, seed 0 (= anchored) | 1.58 | 2.54 | 4.24 | 5.71 |
| v4wide_e2e, seeds 1-2 | 1.44-1.54 | 2.37-2.46 | 3.89-3.90 | 4.90-5.22 |
| v5s (the experiment, for reference) | 1.34-1.35 | 2.24-2.25 | 3.78-3.87 | 5.26-5.44 |

20. v4wide_e2e beats v4wide anchored at 1 s: seed 0 identical, [-0.50, -0.02], [-0.26, +0.10].
    **Fails.**
21. Beats the team's model at 1 s: [-0.26, +0.48], [-0.42, +0.58], [-0.47, +0.41]. **Fails**: a tie.
22. Beats the team's model at 3 s: [-4.23, +0.21], [-5.31, -0.32], [-4.87, +0.24]. **Fails** (seeds 0, 2).

What the numbers say:
- **Where training moved the weights, it helped most at long range.** Seeds 1 and 2 against their
  anchored start, 3 s: [-1.85, -0.35], [-0.83, +0.58]. At 3 s they are the best of every arm on this
  split, v5s included (4.90 and 5.22 against 5.26-5.44): learned forces, trained on what the
  benchmark asks, reach the hand-written ones at long range. At 1 s v5s still leads by 0.13-0.22 cm.
- **Seed 0 never left its start**: no epoch beat it on validation within 12 epochs. The release's
  validation split (20 segments) is a noisy judge; the early stopping rule kept the safe weights.
- **Our rig, where the clean test will be, moved more**: every seed of v4_e2e gained 0.14-0.32 cm at
  1 s on validation (addendum above).

**Decision, as registered.** 20 fails: v4wide_e2e is not main's model on the release; main's claim
there stays v4wide anchored. v4_e2e (our rig) is kept in `out/models/` for the new takes, where
23-25 decide whether it ships.

## Next

1. **Unexpected interventions**: with the impulse hypothesis and elimination, about 95 % correct under
   unmodelled pushes (70 % before). What is left: a lost body whose rival candidate stays hidden to
   the end, and association with weak process models.
2. **Actions without hedging**: a model that reads announced actions (92-93 % correct under
   commanded pushes) without losing accuracy on ordinary motion.
3. **Tumbling** (boxes rotating about horizontal axes; rotation about the vertical axis and rolling
   spheres exist in world v1), a coarse occupancy window of the scene, and tracker-style velocity
   errors.
4. **Collisions between bodies** (they pass through each other in v0 and v1), and deaths of tracks
   and re-identification of born ones (births from unclaimed points exist since point-cloud step 3).
5. **Sim to real**: point clouds, kind and heading heads (`lrn/objects.py`), motion states
   (`lrn/states.py`) and real takes (`lrn/take.py`) exist. Next: more takes, held out as a test
   set; self-supervised fine-tuning on them; the measurement model's jitter on real points.
6. **Calibration**: a learned per-horizon correlation in place of the fully correlated sum.
