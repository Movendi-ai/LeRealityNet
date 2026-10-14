# LeRealityNet

**A minimal, reproducible testbed for reality models: learned physical prediction inside a persistent
predict-observe-compare-correct loop, small enough to train, test and take apart on a laptop.**

![0.5 s predictions on a held-out trajectory](docs/img/hero.gif)

*One held-out trajectory, seen from the side (LeRealityNet v2.1). From its last 32 noisy observations,
each model predicts the next 0.5 s (dots: path end). The box is coming down from a bounce. The
quadratic fit and constant velocity send it through the belt. LeRealityNet lands it on the belt and
follows the belt inside its 1-sigma ellipse (dashed), although it was never told the gravity
(13.1 m/s² here).*

https://github.com/user-attachments/assets/c3592569-4364-49eb-961b-c00e046c414d

*A real take with several irregular plastic balls, in the Rerun viewer (LeRealityNet v3; recorded by a Movendi Reality Engine
running Movendi's IRIS software: four stereo cameras fused, 30 fps, no ground truth). Each ball has its own colour. A solid sphere is the model's belief when
the ball is observed, a faint one when the model only predicts (merged with a neighbour, occluded,
lifted by a hand). White: the measured path. Coloured line: the forecast 0.5 s ahead; the plots
show its error against where the ball is then seen. Note: v3 was trained in simulation only; one noise
scale was tuned on other real takes.*

## What this is

A **reality model** keeps a persistent estimate of the physical world and runs one loop, every frame:

- **predict** where things should be;
- **observe** (when it can see);
- **compare** the two;
- **correct** its estimate.

When a thing is hidden, the prediction carries it. When an observation cannot be explained, that
is a surprise.

LeRealityNet is a testbed for that loop at the smallest size where it is still interesting. It is
not a full reality model. The filter structure, the measurement model and the association are
hand-specified; the dynamics and a compact per-body memory are learned (see Limits). It is built for
the first experiments, with exact ground truth and honest baselines:

- **The world.** Small boxes fall, bounce, ride a moving belt and drop off its end. Every trajectory
  has its own hidden gravity (1-25 m/s²), belt speed, restitution and friction.
- **The model (v3-actions).** Each body carries a **persistent latent state** of 64 numbers, updated
  every frame by a recurrent cell (GRU) from what the loop just learned about the body. A small
  head reads the next acceleration and its uncertainty from that state and the local geometry (the
  belt, the guide rails, the body's shape), and from the actions it is told about (a commanded push).
  That output is exactly the control input and process noise of a Kalman filter. The model never re-reads
  past positions, so whatever it needs from the past has to be carried in those 64 numbers.
- **The loop.** The network runs inside that filter, and is trained inside it, through occlusions.
- **The benchmark.** Five questions a reality model must answer, with fixed seeds, runnable baselines
  and a one-line API for your own model: [docs/benchmark.md](docs/benchmark.md).

Everything runs on a CPU: two to four hours to train one model (v2.1 1.9 h, v3 3.6 h, v3-actions 2.2 h), and minutes
for each benchmark.
The world is simulated, so the ground truth is exact and nothing needs downloading. All the
documentation is indexed in [docs/README.md](docs/README.md).

## How it works

LeRealityNet is a small, open testbed for reality models that keep a running estimate of the physical world and forecast it, one frame at a time, in a predict-observe-compare-correct loop. Its task is tracking and forecasting objects on a conveyor (falling, bouncing, rolling, riding the belt and bouncing off guide rails) from noisy 3D positions, either simulated or fused from a four-camera stereo rig at 30 fps. The model is a compact recurrent network, about 45k parameters with a 64-number memory per object, that serves as the process model inside a Kalman filter.

The physics is split deliberately. The filter hard-codes the kinematics (position and velocity integrate forward, observations correct them), while the network predicts each step's acceleration and its uncertainty. That means it learns the forces itself: gravity (never given, and randomised in simulation), contact, friction, rolling and rails. A variant reads physical parameters such as belt speed and friction as inputs instead.

Everything runs on a laptop in PyTorch with a Rerun viewer, and every comparison is scored on held-out data against rules fixed before the run.
It is built to answer one research question: when does synthetic data train and validate physical AI better than real data?

The default model (v3-actions) is trained in simulation with ground truth: ordinary supervised learning on synthetic data. The one thing it adapts from real observations is a single noise setting, tuned on a few recordings from a physical conveyor rig.

Because the model runs in a predict-observe-compare-correct loop, each observation it did not predict is a training signal that needs no labels. LeRealityNet can train on that signal alone, and it has been tried in several forms: real only, fine-tuned, anchored, and physics-given (laws learned in simulation, plus 5 physical parameters).

So the shipped model is "trained in simulation, able to self-train". Self-training is a research question here, not a property of the shipped model.

## What we learned about synthetic and real data

From the pre-registered experiments E1 to E8 (the paper's summary:
[papers/self-training-physical-ai](papers/self-training-physical-ai/README.md)):

1. **Simulation teaches the laws, not the system.** Even an exact twin leaves each installation to be identified.
2. **Self-training wins on its own system, but makes a specialist** that transfers worse.
3. **A system is particular by a few numbers.** Given its five physical parameters, a simulation-trained
   model matches one trained there with ground truth; identifying them from observations gets half-way.
4. **Contacts belong with the laws, their parameters with the system.** It halves the contact error for
   spheres, not for elongated objects.
5. **On real cube tosses, start from simulation, then adapt.** The twin fine-tuned on the tosses is best,
   from a twin whose cube tumbles most of all. The tosses improve the motion between impacts, not the impacts:
   seeing the cube's orientation helps the twin there, but no fine-tuned model gets below about 15 mm.

## Results (v3-actions, 3 seeds, held-out test sets)

The current release is **v3-actions** (`checkpoints/v3-actions/`): v3's recipe, trained on world v1
(half the bodies are spheres that roll, half the belts have guide rails), and it also reads the
actions it is told about. Without actions it is level with v3. The tables below are world v1, with
v3 and v2.1 (trained on world v0) for comparison. On world v0, v3-actions, v3 and v2.1 are level
(0.5 s forecast p50 2.0-2.1 mm; [docs/results.md](docs/results.md)).

**Where will it be?** Median position error over 100,000 test windows. Every baseline starts from
a least-squares fit whose length was chosen on validation (`python -m lrn.baselines`).
[Full tables, by regime and by shape, with bootstrap intervals and proper scoring](docs/results_gate_v1.md).

| process model | all, 0.133 s | all, 0.5 s | free flight, 0.5 s | landing, 0.5 s | bounce, 0.5 s | spheres, 0.5 s |
|---|---|---|---|---|---|---|
| constant velocity | 3.3 mm | 20.2 mm | 405 mm | 277 mm | 255 mm | 30.1 mm |
| ballistic, **given the true gravity** | 2.8 mm | 14.0 mm | **5.1 mm** | 708 mm | 110 mm | 24.3 mm |
| quadratic fit (gravity estimated from 32 frames) | 3.8 mm | 23.5 mm | 14.5 mm | 719 mm | 305 mm | 22.3 mm |
| LeRealityNet v2.1 (trained on world v0) | 1.6 mm | 7.7-8.0 mm | 8.4-9.2 mm | 25.3-26.5 mm | 44.0-45.1 mm | 22.6-24.6 mm |
| LeRealityNet v3 | 1.2 mm | 4.4 mm | 7.3-8.1 mm | 17.4-18.2 mm | 35.0-35.5 mm | 7.0-7.3 mm |
| **LeRealityNet v3-actions** (never given gravity) | **1.3 mm** | **4.6 mm** | 7.8-8.0 mm | **17.7-18.2 mm** | **35.1-36.1 mm** | **7.3-7.4 mm** |

LeRealityNet is the only model that holds across regimes:
- landings: about 15x better than the best baseline;
- bounces: about 3x better;
- rolling spheres: about 3x better, where v2.1 was no better than the baselines.

In free flight it also beats the quadratic fit that estimates gravity from the same 32 frames.
Only the ballistic model that is handed the true gravity does better there.

**Is it still there, and is it the same one?** The body is hidden for a while, and a look-alike
appears 2-20 cm away when it comes back. [Full tables](docs/results_loop_v1.md).

| process model in the same Kalman filter | identity kept after 0.1 / 0.25 / 0.5 / 1 s hidden | error at reappearance after 1 s |
|---|---|---|
| constant velocity | 0.93 / 0.85 / 0.76 / 0.62 | 182 mm |
| ballistic, given the true gravity | 0.93 / 0.85 / 0.74 / 0.60 | 190 mm |
| quadratic fit | 0.91 / 0.81 / 0.64 / 0.50 | 450 mm |
| LeRealityNet v2.1 (seed 0) | 0.98 / 0.97 / 0.93 / 0.88 | 38 mm |
| LeRealityNet v3 | 1.00 / 1.00 / 0.98-0.99 / 0.95 | 14-15 mm |
| **LeRealityNet v3-actions** | **1.00 / 1.00 / 0.99 / 0.95** | **15-16 mm** |

**Did something impossible happen?** Half the test trajectories get one unphysical push. A model
that knows physics should flag the push and not the landings.

| process model | AUROC, pushes vs landings | at the threshold that catches 95 % of pushes: landings flagged |
|---|---|---|
| constant velocity | 0.29 | 86 % |
| quadratic fit | 0.29 | 86 % |
| **LeRealityNet v3-actions** (v3 the same) | **0.999** | **0.0 %** |

**Several bodies, unlabeled observations** (world v0). Four bodies per scene. Each is hidden at
random, and the sensor never says which observation is which. Association is greedy inside the
99 % gate, plus two rules for lost bodies, the impulse hypothesis and elimination (see H2 below).
[Full table](docs/results_multi.md).

| process model | associations correct | identity swaps | tracks holding their own body at its last sighting |
|---|---|---|---|
| constant velocity | 76.5 % | 9.3 % | 55 % |
| LeRealityNet v3 | 99.5-99.6 % | 0.02-0.04 % | 99.3-99.4 % |
| **LeRealityNet v3-actions** | **99.6 %** | **0.04-0.09 %** | **99.3-99.6 %** |
| LeRealityNet v3-actions, impulse hypothesis only | 99.2-99.4 % | 0.02-0.03 % | 98.8-99.3 % |
| LeRealityNet v3-actions, neither rule | 97.2-97.6 % | 0.02-0.03 % | 97.5-98.2 % |

![Identity through occlusion, seen from above](docs/img/multi.gif)

*One test scene from above, with four bodies on the belt (v2.1). A body is hollow while hidden. Each track
is a ring in the color of the body it should follow, with a dot in the color of the body whose
observation it currently holds. On the left, constant velocity loses track and swaps identities
(rings and dots disagree). On the right, LeRealityNet keeps every body.*

Filtering with every frame observed: 0.61 mm median error (v3 0.60-0.61), against 2.0 mm for the raw
observations, 1.82 mm with constant velocity and 0.88 mm with v2.1.

![Forecasting error by regime](docs/img/forecast.png)
![Identity through occlusion and surprise](docs/img/loop.png)

The next three studies run in world v0, on v3-actions, v3 and v2.1, 3 seeds each. The v2.1
numbers reproduce the earlier runs exactly.

### What hidden physics does its state carry?

Gravity, belt speed, restitution and friction are never given to the model. After the loop has
watched a body for a while, a linear probe is fitted from the state the model carries to each
hidden variable, and scored on held-out trajectories (R²: 1 = fully decodable, 0 = no better than
guessing the mean). [Full table](docs/results_probe.md) (v3-actions seed 0; v3 and v2.1 seed 0 in
[results_probe_v3.md](docs/results_probe_v3.md) and [results_probe_v2.1.md](docs/results_probe_v2.1.md)).

| state probed | gravity after 45 / 90 / 150 frames | belt speed after 90 frames | restitution after 90 frames |
|---|---|---|---|
| **v3-actions latent state** (64 numbers) | **0.70-0.71 / 0.60-0.66 / 0.49-0.60** | 0.28-0.46 | **0.29-0.42** |
| v3 latent state (64 numbers) | 0.60-0.67 / 0.47-0.58 / 0.41-0.51 | 0.38-0.46 | 0.26-0.27 |
| v2.1 latent state (64 numbers) | 0.58-0.62 / 0.42-0.46 / 0.33-0.35 | 0.38-0.44 | 0.24-0.27 |
| v1.1 window MLP's hidden features (128) | 0.42 / 0.31 / 0.22 | 0.21 | 0.13 |
| raw 32-frame window of positions (96) | 0.10 / 0.02 / 0.00 | 0.07 | -0.01 |

After most bodies have landed, the recent window no longer shows gravity. The latent state keeps
much of it, and each release keeps more (R² at 150 frames: v2.1 0.33-0.35, v3 0.41-0.51,
v3-actions 0.49-0.60), though it still decays. Trained with pushes, v3-actions also keeps more of
the restitution; belt speed varies more between its seeds. Decodability shows the information is there, not that the model uses it. Friction is
not decodable from any state (R² about 0), since it only shows while a body slides. Belt speed,
restitution and friction are hidden per-trajectory variables that the model may or may not need to
represent; the probe measures what it chose to keep.

### Hypotheses H1 and H2 of the reality-model position paper

LeRealityNet tests the first two falsifiable hypotheses of the reality-model position paper
(L. H. Leroy, *Reality Models Must Discover Their Own Dimensions*, in preparation), section 6.
[Full tables](docs/results_hypotheses.md).

**H1: persistence improves prediction when observations are missing.** Same model, same filter,
and a body hidden for 0.5 s. Three conditions:
- **persist:** keep predicting through the gap;
- **truncate:** hold the last estimate;
- **reset:** rebuild the state from new observations.

| after a 0.5 s gap (v3-actions) | state error, next 10 frames | NLL per observation | 0.5 s forecast from 5 frames after | identity at reappearance |
|---|---|---|---|---|
| persist | **0.9 mm** | **-15.1** | **2.4-2.8 mm** | **0.99** |
| truncate | 4.3-4.7 mm | +139 to +164 | 33-75 mm | 0.16 |
| reset | 1.4-1.5 mm | -13.8 | 12.4-12.7 mm | n/a |

Supported in this testbed, and v3-actions is level with v3 and v2.1 (persist: 0.9 mm, 2.2-2.8 mm,
0.99). For a
model with a persistent memory, holding a stale state (truncate) is worse than forgetting it
(reset), and both are far worse than persisting. The forecast column continues the loop from its
own state 5 frames after reappearance. For constant velocity, persistence brings no benefit (state
error 1.88-1.89 mm and forecast about 77 mm in all three conditions): persistence pays when there
is a dynamics model worth persisting.

**H2: predictive attribution improves continuity.** Several bodies, unlabeled observations.
Association by the predicted state, against the same association by each track's last position.
Each mode gets its own noise scale, tuned on separate validation scenes (the last-position mode
picks the widest gate on its grid):

| association | ordinary scenes: correct / swaps | scenes with unexpected pushes: correct / swaps |
|---|---|---|
| **LeRealityNet v3-actions, predicted + both rules** | **99.6 % / 0.04-0.09 %** | **95.0-95.1 % / 0.16-0.23 %** |
| LeRealityNet v3, predicted + both rules | 99.5-99.6 % / 0.02-0.04 % | 94.4-94.5 % / 0.18-0.24 % |
| LeRealityNet v2.1, predicted + both rules | 99.2-99.4 % / 0.13-0.15 % | 94.3-94.5 % / 0.27-0.32 % |
| LeRealityNet v3-actions, predicted + impulse hypothesis | 99.2-99.4 % / 0.02-0.03 % | 90.2-90.4 % / 0.12-0.17 % |
| LeRealityNet v3-actions, predicted | 97.2-97.6 % / 0.02-0.03 % | 70.5-70.7 % / 0.07-0.10 % |
| LeRealityNet v3, predicted | 97.4-97.7 % / 0.01-0.03 % | 70.4-70.7 % / 0.05 % |
| LeRealityNet v2.1, predicted | 96.9-97.7 % / 0.01-0.02 % | 70.0-70.8 % / 0.05-0.09 % |
| LeRealityNet v3-actions, last position | 45.7-47.0 % / 9.2-11.3 % | 40.6-42.1 % / 10.5-12.4 % |
| constant velocity, predicted + both rules | 67.4 % / 14.9 % | 66.9 % / 15.4 % |
| constant velocity, predicted | 63.1 % / 11.1 % | 61.9 % / 11.5 % |
| constant velocity, last position | 57.0 % / 18.8 % | 55.3 % / 19.3 % |

Supported in this testbed. The failure mode the draft warns about is also visible: with
association alone, the learned model falls from about 97 % to about 70 % correct under unexpected
pushes, while constant velocity barely moves (63 % to 62 %). A confident model is hurt more by the
impossible. The tracks are not confused (swaps stay under 0.1 %); they are lost. A push moves the
body out of the gate in one frame, and the track never finds it again.

Two rules fix most of it, each pre-registered in `docs/design.md`:
- **The impulse hypothesis.** A track that had its body on the last frame and suddenly finds
  nothing, while an observation is left unclaimed, may take it if an unknown push of about 1 m/s
  explains it. A hidden body leaves no observation behind, so hidden tracks are not fed strays, the
  failure of earlier recovery rules. Under pushes: 70 % to 90 % correct.
- **Elimination,** for bodies pushed while hidden. They reappear far from their track, and any gate
  wide enough to reach them reaches other tracks too. Instead: an observation nobody claims belongs
  to a track that holds nothing, and a track that finds its own body again is crossed off. The last
  candidate takes the stray. Under pushes: 90 % to 95 % correct.

With both, v3-actions is right 95.0-95.1 % of the time under pushes nobody announced (97.5-97.7 %
when every push is announced, below). Ordinary scenes gain too
(99.6 %); swaps stay under 0.3 %. Both rules need a confident model: constant velocity gains 5
points but its swaps rise from 11-12 % to 15 %. What is left is open problem 4
([docs/open_problems.md](docs/open_problems.md)).

### Actions: commanded vs unexpected interventions

A reality model should account for the actions it knows about and stay surprised by the ones it
does not. An announced push can be accounted for in two ways:
- **Learned:** the release, v3-actions, reads the impulse as an input, in its head and in its
  memory. It was trained with half the training trajectories pushed once and every push announced.
- **Supplied physics:** the filter adds the commanded velocity impulse to its own velocity. This is
  the default for any model that does not read actions, such as v3 and v2.1.

Same pushed scenes, 3 seeds ([full table](docs/results_actions.md)):

| model, push | associations correct: alone / with both rules | swaps with both rules | push surprise (median NIS) | pushes flagged |
|---|---|---|---|---|
| v3-actions, push not announced | 70.5-70.7 / 95.0-95.1 % | 0.16-0.23 % | 236-238 | 99.8-99.9 % |
| **v3-actions, push announced, read by the model** | **93.4-94.2 / 97.5-97.7 %** | 0.53-0.64 % | **2.4-2.9** | **1-2 %** |
| v3, push announced, applied by the filter | 81.8-82.7 / 96.8-97.0 % | 0.15-0.21 % | 3.2-3.8 | 8-13 % |
| v2.1, push announced, applied by the filter | 83.8-85.0 / 96.4-97.3 % | 0.31-0.43 % | 4.8-5.2 | 20-26 % |
| v2-actions, push announced, read by the model | 92.4-93.0 / 96.5-96.7 % | 0.89-0.99 % | 6.9-7.1 | 28 % |

All stay surprised by pushes they are not told about. The two rules keep the surprise and act on
it: the push is still flagged, and the track follows the body. Supplied physics recovers most of
the gain for free. Reading the action recovers more, because the memory also learns what the push
means for the motion that follows: v3-actions is right 93-94 % of the time with association alone,
97.5-97.7 % with the rules, and almost never alarmed by a push it was told about. With announced
pushes the rules cost more swaps (0.5-0.6 %, against 0.1-0.2 % without them). Its predecessor,
v2-actions, paid for reading actions in ordinary forecasting (landings 23 % worse). v3-actions does
not: in world v1, landings are unchanged and all windows cost 0.2 mm (4.6 against 4.4 mm), which
is why it is now the default (pre-registered in `docs/design.md`).

The gravity-given network (`learned_g`, v2.1, 1 seed) is about equal on the all-window medians. It
is better in bounces (11.9 vs 36-38 mm at 0.5 s), where knowing g exactly still helps.
[docs/design.md](docs/design.md) tells how each number was reached, including the mistakes the
harnesses caught and the ideas that failed.

## Beyond box centres: point clouds, rotation, real recordings

The benchmark above observes box centres in a world without rotation. The same loop now runs on
point clouds, in a world that rotates, and on real recordings.

- **Point clouds** (`lrn/cloud.py`). A synthetic rig of two stereo depth cameras renders only what
  the cameras see, with depth noise that grows with distance and exact occlusion.
  - A learned measurement model reads each object's points and returns its centre, its own
    uncertainty (the Kalman filter's R) and its extent. The centre error is 1.5 mm, against
    17.6 mm for the raw centroid (`lrn/pointenc.py`, `docs/results_pointenc.md`).
  - Tracks claim their points by attention over their predictions, and unclaimed points start new
    tracks (`lrn/attend.py`, `docs/results_attend.md`). Under unannounced pushes, identity is kept
    97.4 % of the time, against 92.0 % for clusters with a tuned gate.
- **World v1: rotation** (`docs/benchmark.md`, v1). Half the bodies are spheres that roll: a
  sphere set down on a moving belt rolls away at 2/7 of the belt's speed relative to it, and
  rolling resistance brings it up to speed. Boxes spin about the vertical axis, and half the belts
  run between guide rails. `lrn/objects.py` adds a kind head (sphere or box, 97.6 % correct) and a
  heading head (2 degrees) to the measurement model (`docs/results_objects.md`).
- **Real recordings** (`lrn/take.py`, format in [docs/data_format.md](docs/data_format.md)): fused
  clouds from calibrated stereo cameras, in the format partners receive and contribute. The real
  takes here come from a Movendi Reality Engine running Movendi's IRIS software. With no
  ground truth, the loop scores itself against observations it has not seen yet.

  On a held-out test set of real takes (8 takes, 25 single-object tracks, never used for training
  or tuning), v3 forecasts 0.5 s ahead with a 38 mm median error and a 144 mm 90th percentile,
  against 51 and 169 mm for constant velocity ([docs/results_real_takes.md](docs/results_real_takes.md)).
  Its noise scale is tuned on the other 16 takes. That single number is the adaptation that works
  with this little data: four variants of self-supervised weight fine-tuning did not improve the
  median, and replacing the model's own sigma with a fixed filter noise makes it worse
  ([docs/results_real_takes_filter_noise.md](docs/results_real_takes_filter_noise.md)).

  ![A real take in the Rerun viewer](docs/img/real_take.gif)

  *A real take (Movendi Reality Engine with IRIS: four stereo cameras fused, 30 fps) in the Rerun viewer: an irregular plastic ball rolls down the
  belt between guide rails. White: its measured path. Blue: the model's belief (v3, told it is a
  sphere). Orange: its forecast 0.5 s ahead. One frame in five, real time.*

  The video at the top is made with `python -m lrn.tracklets TAKE --save run.rrd`.
- **Does synthetic validation predict real performance?** (`lrn/sim2real.py`,
  [docs/sim2real.md](docs/sim2real.md)). Over 25 models, the standard synthetic benchmark ranks
  models only weakly like the real test does (Spearman +0.48); one matched to the deployment's
  objects and sensor ranks them well (+0.83). Training on unlabelled real takes improves the tail
  but not the median, and transfers worse to another session. The pre-registered experiments E1-E5 that followed are in
  [docs/preregistration.md](docs/preregistration.md).
- **Self-supervised training** (`lrn/selfsup.py`, `docs/results_selfsup.md`). Fine-tuned on noisy
  30 fps observations only, a model adapting to a new world matches the gain that ground truth
  gives (two seeds: 7.4-7.5 mm against 7.1-7.6 mm at 0.5 s, from 15.5 mm). This is how real takes can improve the model without labels.
- **Real cube tosses with ground truth** (`lrn/toss.py`, `lrn/e6.py`,
  [docs/results_e6.md](docs/results_e6.md)). The public ContactNets dataset (570 tosses of a 10.5 cm
  cube, tracked at 148 Hz; clone it from github.com/DAIRLab/contact-nets, it is not shipped here).
  On the 82 test tosses, 0.25 s ahead: a twin of the rig trained in simulation 15.7-17.1 mm, the same
  architecture self-trained on the tosses alone 19.3-29.5 mm (best at 0.1 s and away from impacts,
  worst at them), and the twin fine-tuned on the tosses 12.0-13.1 mm, the best; constant velocity
  70.3 mm. Contacts placed by the cube's observed orientation do worse than a flat support.
- **Motion states** (`lrn/states.py`, `docs/results_states.md`): static, carried by the belt,
  moving on it (sliding or rolling) or airborne, read from the model's memory. Balanced accuracy is
  0.96, against 0.70 from the filter's state alone.
- **An experiment outside the principle: v5** (branch `experiment/v5-physics-residual`). Hand-written
  sphere physics with a few fitted numbers, plus a small learned correction, trained on real conveyor
  tracks. It is not a reality model in our sense (the forces are written, not learned), so it is kept
  apart, to see what it buys. On a Movendi team's own conveyor benchmark it beats their best model
  at 1 and 3 s ([docs/design.md](docs/design.md), "The team's release: outcome").

```bash
python -m lrn.cloud --save out/cloud.rrd          # a rendered scene: points by source, truth, detections
python -m lrn.attend                              # attention vs clusters, several bodies (about 25 min)
python -m lrn.objects                             # world v1: kind and heading from points
python -m lrn.take PATH/TO/TAKE --save out/take.rrd   # a real recording, scored without truth
python -m lrn.tracklets PATH/TO/TAKE --save out/run.rrd   # every object of a take, v3 predicting every frame
python -m lrn.selfsup                             # self-supervised vs supervised fine-tuning (about 45 min)
python -m lrn.states --model checkpoints/v2.1/learned_s0.pt
python -m lrn.toss PATH/TO/contact-nets           # the cube tosses' statistics, and the twin's
python -m lrn.e6 twins --seed 0 [--hybrid]        # E6's twins of the rig, in simulation (seeds 0, 1; 2-4 h each)
python -m lrn.e6 run PATH/TO/contact-nets         # E6: twin, self-training, anchored, contacts (several hours)
python -m lrn.e6 view PATH/TO/contact-nets        # four test tosses with each model's forecasts -> out/e6_tosses.rrd
```

## Quickstart

Requires Python 3.12 or newer (macOS ships 3.9: use `python3.12`, or [uv](https://docs.astral.sh/uv/)).

```bash
git clone https://github.com/lerealitynet/LeRealityNet && cd LeRealityNet
python3.12 -m venv .venv && source .venv/bin/activate     # or: uv venv -p 3.12 && source .venv/bin/activate
pip install -e ".[test,viz]"          # numpy + torch; viz adds the Rerun viewer
pytest -q                             # the test suite, about a minute
python -m lrn                         # every harness, with what it does
```

On Linux without a GPU, install the CPU build of torch first (a much smaller download):
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

**See it.** The shipped checkpoints in `checkpoints/v3-actions/` are used when you have not trained
your own (`checkpoints/v3/` holds v3, the same without actions, used for the real-data results;
`checkpoints/v2.1/` an earlier release, trained on world v0 only).

```bash
python examples/tour.py               # about 1 s: one box through an occlusion and a push, frame by frame
python -m lrn.view                    # 4 trajectories: truth vs every model's 0.5 s rollout
python -m lrn.view --multi            # several bodies: identity kept (or swapped) through occlusion
python -m lrn.view --world v1         # world v1: rolling spheres, turned boxes, guide rails
python -m lrn.view --save out/showcase.rrd   # or write a recording, open later with: rerun out/showcase.rrd
```

The viewer is [Rerun](https://rerun.io) (MIT / Apache-2.0). Drag the `frame` timeline at the bottom
to scrub, or press play.

**Train it.**

```bash
python -m lrn.train --seed 0 --world v1 --actions --train-kicks 0.5   # v3-actions, 2-4 h on a laptop CPU -> out/models/learned_s0.pt
python -m lrn.train --seed 0 --world v1   # v3: the same without actions (latent, world v1, 20k steps)
python -m lrn.train --seed 0          # v2.1: the same on world v0
python -m lrn.train --seed 0 --g-given   # the ceiling: gravity handed to the network
python -m lrn.train --seed 0 --arch mlp --steps 10000  # v1.1: the window MLP with a residual on a parabola (~40 min)
```

**Benchmark it.** Each harness prints its table and writes a json and a markdown table to
`out/results/`, which is yours and untracked. It scores the baselines plus your models in
`out/models/`, or the shipped checkpoints if you have none, and prints which models it used. Each
takes under a minute.

```bash
python -m lrn.gate                    # forecasting
python -m lrn.loop                    # persistence, identity, surprise, filtering (tunes the noise scales)
python -m lrn.multi                   # several bodies (after lrn.loop: it uses those tuned scales)
python -m lrn.hypotheses              # H1 and H2 of the position paper (after lrn.loop)
python -m lrn.probe --model checkpoints/v2.1/learned_s0.pt --mlp checkpoints/v1.1/learned_s0.pt
python -m lrn.actions --models checkpoints/v2.1/learned_s0.pt checkpoints/v2-actions/learned_actions_s0.pt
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
        # scene: (B, 13) sim.SCENE_COLS. Visible geometry: x_end (where the belt ends), z_floor,
        #        hx, hy, hz (half-extents), and in world v1 shape, rail_w, rail_h. The hidden
        #        physics g, vb, e, mu, crr: reading them is cheating (see docs/benchmark.md).
        a = torch.zeros_like(v)           # total acceleration in m/s^2, gravity included
        return a, None                    # (B, 3), and its per-axis std, or None

print(forecast(MyModel())["h30"]["all"])  # zeros = constant velocity from a 4-frame velocity
print(loop_suite(MyModel())["persistence"]["60"]["all"])
```

To correct the start of the open-loop rollout as well, add
`init_state(hist, scene) -> (dp, sigma_p, dv, sigma_v)`, as the baselines in `lrn/predict.py` do. A
model with its own memory, like LeRealityNet v3 (LatentNet), implements `init_latent`, `update_latent` and `accel_latent`
instead (see `lrn/latent.py`), and the loop carries its state.

[examples/custom_predictor.py](examples/custom_predictor.py) is a complete hand-engineered physics
model, scored in about 2 seconds on a reduced test set. Use the defaults of `forecast(pred)` and
`loop_suite(pred)` for numbers comparable with the tables above. The rules (splits, seeds, what
counts as cheating, how to report) are in [docs/benchmark.md](docs/benchmark.md).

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

## Architecture

```mermaid
flowchart LR
    O[observation<br/>or nothing] --> C{compare<br/>NIS = surprise}
    P[predict<br/>LeRealityNet: a, sigma_a from h] --> C
    C -->|seen| K[correct<br/>Kalman update]
    C -->|hidden| H[persist<br/>prediction stands]
    K --> U[update memory<br/>h = GRU of innovation, geometry]
    H --> U
    U --> S[(state per body<br/>p, v, P and latent h)]
    S --> P
```

| file | what it holds |
|---|---|
| [`lrn/sim.py`](lrn/sim.py) | the world: 240 Hz integration, 60 Hz frames, belt, drop, floor, hidden physics, optional unphysical pushes, multi-body scenes |
| [`lrn/latent.py`](lrn/latent.py) | LatentNet (v2 and later): a 64-float recurrent memory per body, updated from the normalised innovation, the velocity and the local geometry; a head reads acceleration and sigma from it. 46.4 k parameters in v3-actions (45.4 k in v3, 43.8 k in v2.1) |
| [`lrn/model.py`](lrn/model.py) | DynamicsNet (v1, v1.1): an MLP over the last 32 positions, their quadratic fits and the local geometry |
| [`lrn/predict.py`](lrn/predict.py) | the one rollout every predictor goes through, the uncertainty algebra, the baselines (constant velocity, ballistic, quadratic fit) |
| [`lrn/loop.py`](lrn/loop.py) | the reality-model loop (a batched Kalman filter with a pluggable process model and per-body memory), its in-loop training loss, and the persistence, identity, surprise and filtering benchmarks |
| [`lrn/multi.py`](lrn/multi.py) | several bodies with unlabeled observations: gated association, identity metrics |
| [`lrn/hypotheses.py`](lrn/hypotheses.py) | the position paper's H1 (persistence) and H2 (predictive attribution) |
| [`lrn/probe.py`](lrn/probe.py) | linear probes of the model's state for the hidden physics |
| [`lrn/actions.py`](lrn/actions.py) | commanded vs unexpected interventions, for models that read actions |
| [`lrn/train.py`](lrn/train.py) | training: the in-loop NLL through random occlusions plus the open-loop NLL over 0.5 s |
| [`lrn/gate.py`](lrn/gate.py), [`lrn/bench.py`](lrn/bench.py) | the forecasting benchmark and the public benchmarking API |
| [`lrn/baselines.py`](lrn/baselines.py) | chooses each baseline's fit length on validation |
| [`lrn/view.py`](lrn/view.py) | the Rerun viewer |
| [`lrn/data.py`](lrn/data.py) | episodes on the device, sampled as (trajectory, frame) windows; the regimes the tables split by |
| [`lrn/states.py`](lrn/states.py) | motion states (static, carried, moving, airborne) read from the model's memory |

Point clouds and real recordings:

| file | what it holds |
|---|---|
| [`lrn/cloud.py`](lrn/cloud.py) | what stereo depth cameras see of the simulated world, and a classical frontend (clusters to centroids) |
| [`lrn/pointenc.py`](lrn/pointenc.py), [`lrn/objects.py`](lrn/objects.py) | learned measurement models: an object's points to its position, uncertainty and extent (ObjectNet adds kind and heading) |
| [`lrn/attend.py`](lrn/attend.py) | points attributed to tracks by attention, and tracks born from unclaimed points |
| [`lrn/take.py`](lrn/take.py), [`lrn/tracklets.py`](lrn/tracklets.py) | real recordings ([format](docs/data_format.md)): reading a take, per-object tracks, the real-data test set and its viewer |
| [`lrn/selfsup.py`](lrn/selfsup.py) | self-supervised training from the loop's own prediction errors, on observations only |
| [`lrn/sim2real.py`](lrn/sim2real.py) | whether synthetic validation predicts real performance ([summary](docs/sim2real.md)) |

Pre-registered experiments on self-training (each one's rules written before it ran):

| file | what it holds |
|---|---|
| [`lrn/reality.py`](lrn/reality.py) | a richer world that plays "reality" against world v1 as the "digital twin", at a chosen complexity |
| [`lrn/e1.py`](lrn/e1.py) | E1: when a twin loses to self-training, the observation budget (E1b), calibration (E1c), diversity (E1d) |
| [`lrn/e2.py`](lrn/e2.py), [`lrn/e2c.py`](lrn/e2c.py), [`lrn/e2c_real.py`](lrn/e2c_real.py) | E2: which part of a model to self-train; E2c: a model that reads physical parameters and identifies them |
| [`lrn/e3.py`](lrn/e3.py) | E3: continual self-training across installations |
| [`lrn/e4.py`](lrn/e4.py) | E4: real data from other days, and a new shape (eggs) |
| [`lrn/e5.py`](lrn/e5.py) | E5: a hybrid with contacts applied explicitly in the filter |
| [`lrn/toss.py`](lrn/toss.py), [`lrn/e6.py`](lrn/e6.py) | E6: real cube tosses with ground truth (the public ContactNets dataset), a designer's twin of their rig, contacts that know the cube's orientation |
| [`lrn/e6b.py`](lrn/e6b.py) | E6b: how many real tosses the anchored fine-tune needs, and what its simulated mix does |
| [`lrn/e7.py`](lrn/e7.py) | E7: a twin that tumbles (`toss.simulate_tumbling`, a rigid cube with contacts at its corners) against E6's |
| [`lrn/e7b.py`](lrn/e7b.py) | E7b: the tumbling twin with a stable recipe (lr 5e-4, a guard against gradient spikes), three seeds |
| [`lrn/e8.py`](lrn/e8.py) | E8: the impacts, with the orientation observed (`toss.touch_offset`), and the simulator from the tracked state as a reference |

How the model got here, each step measured ([docs/design.md](docs/design.md)):

1. **Memory is gravity.** A window MLP needs 32 frames to estimate gravity well enough (8 frames
   cost about 90 mm at 0.5 s in free flight).
2. **Train the process model inside the loop it will run in.** Trained open-loop only, the network
   was a poor filter (worse than the raw observations). Trained through the same differentiable
   Kalman filter with random occlusions, it became a good one.
3. **Start from the physics a careful engineer would write** (v1.1). A learned correction on top of
   a parabola through the last 32 frames cut the free-flight error by about 40 % (38 -> 22 mm).
4. **Replace the window with a persistent memory** (v2). A 64-number recurrent state per body,
   trained in the loop, beat the window model on every benchmark on 3-seed means (a tie at the
   0.1 s gap), halved free flight again, and keeps more of the hidden gravity after the body has
   landed (probe R² 0.36 vs 0.22 at 150 frames; 0.33 for v2.1).
5. **Train it longer** (v2.1). 20k steps instead of 10k: landings at 0.5 s from 27 to 19 mm, and
   free flight from 11 to 9 mm.
6. **Train it on the world it will see** (v3). Trained on world v1 (rolling spheres, guide rails) and
   reading the body's shape and the rails: 0.5 s error in world v1 from 7.7-8.0 to 4.4 mm, spheres
   from 23-25 to 7 mm. Without the shape input it reaches 4.6 mm, so most of the gain is the training
   world, not the shape.
7. **Tell it the actions** (v3-actions). Half the training trajectories pushed once, every push
   announced as an input. Announced pushes: 93-94 % of associations correct, against 82-83 % for v3
   with the push applied by the filter. Unlike v2-actions it does not hedge: landings are unchanged
   (17.7-18.2 mm), and the cost is 0.2 mm on all windows (4.6 against 4.4 mm). Pre-registered in
   `docs/design.md`.

## Limits

- **Hand-specified structure.** The Kalman filter's state (position, velocity, covariance), the
  measurement model and the association (hard, greedy on NIS) are given. The support space is 3-D
  space. The dynamics and a compact per-body memory are learned.
- **Unexpected interventions.** Under unmodelled pushes, multi-body association falls from about
  99.6 % to about 95 % correct with two hand-written rules (to about 70 % without them). A lost
  body whose rival candidate stays hidden is not found, and the rules add swaps with weak process
  models ([docs/open_problems.md](docs/open_problems.md), problem 4).
  The two rules are tested in simulation only. In the 24 real takes, two or more objects are live
  at once for about 37 s in all, and the moments a hand pushes objects are filtered out.
- **Bounces** remain the hardest simulated regime: 35-36 mm at 0.5 s for v3 in world v1. Most of
  them are bodies falling off the belt end, with an unknown gravity; given g, 12-13 mm. Identifying
  g from each body's own flights brings them to 23-25 mm, but missed its pre-registered bar on one
  seed and does not ship ([docs/open_problems.md](docs/open_problems.md), problem 3).
- **Scope.** The benchmark v0 world is translation only, with box-centre observations. World v1
  adds rotation (rolling spheres, spinning boxes) and guide rails, and the point-cloud pipeline
  covers both. Bodies do not collide with each other, and boxes do not tumble. The model runs at
  60 Hz: slower sensors are handled (a 30 fps take is every other step observed), irregular
  timestamps are not.
- **Sim-to-real.** On clean single-object real tracks from other days, v3 (trained in simulation)
  ties constant velocity ([E4](docs/results_e4_balls.md)); its real error sits in the few windows
  with an abrupt change, contacts above all ([contact split](docs/results_contact_split.md)).
  Applying contacts explicitly halves that error for spheres but not for elongated objects, which the
  model has no orientation for ([E5b](docs/results_e5b.md)). On real cube tosses with ground truth
  ([E6](docs/results_e6.md)), a twin of the rig trained in simulation beats self-training on the
  tosses (16-17 vs 19-30 mm at 0.25 s), and the twin fine-tuned on them is better (12-13 mm). A twin
  whose cube tumbles, trained with a stable recipe and fine-tuned the same way, is best (8-10.5 mm).
  The tosses improve the motion between impacts, not the impacts, and the tumbling twin is worse at
  impacts on every seed ([E6b](docs/results_e6b.md), [E7](docs/results_e7.md),
  [E7b](docs/results_e7b.md)). Seeing the cube's orientation helps the twin at impacts, but after
  fine-tuning every model is at 15-17 mm there, against 7.4 for the simulator started from the
  tracked state ([E8](docs/results_e8.md)). The
  standard synthetic benchmark ranks
  models only weakly the way real takes do ([sim2real](docs/sim2real.md)), and the learned
  measurement model jitters more on real points than on rendered ones (`docs/design.md`).
- **Uncertainty is conservative** open-loop (v3, world v1: 1-sigma coverage 0.82 at 0.133 s and
  0.86 at 0.5 s, against 0.683). In the loop, one noise scale is tuned per model.
- **Simulated world.** The point is a clean, exact testbed for ideas that then have to survive real
  sensors.

Well-posed research questions, each with the number to beat and the harness that measures it, are
in [docs/open_problems.md](docs/open_problems.md). Planned next: robustness to unexpected
interventions, collisions, tumbling, track death, more real takes as a test set, and calibrated
long-horizon uncertainty. Contributions are welcome:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Community

LeRealityNet is open to everyone: new predictors, benchmark tasks, baselines, real-data readers, bug
reports and results are all welcome. [Movendi](https://movendi.ai) started the project and maintains
it with contributors from other organisations; see [CONTRIBUTING.md](CONTRIBUTING.md) to get started,
[GOVERNANCE.md](GOVERNANCE.md) for how decisions are made and how to become a maintainer, and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Data

Everything simulated is reproducible from this repository: the simulator, the benchmarks, the seeds
and the checkpoints (all trained in simulation only). The real recordings (multi-camera conveyor
takes) belong to Movendi and are not distributed here; their format is documented in
[docs/data_format.md](docs/data_format.md), so the real-take harnesses run on any recordings in that
format, and the results on Movendi's takes are reported in `docs/` as measured.
<!-- TODO before launch: replace or extend this paragraph with the data option Movendi chooses
(a released sample of takes, or a privately scored leaderboard); see docs/going_public.md. -->

## Citing

If LeRealityNet is useful in your work, please cite it. GitHub's "Cite this repository" button uses
[CITATION.cff](CITATION.cff).

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
