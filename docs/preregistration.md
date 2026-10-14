# Pre-registered experiments (E1-E5)

The experiments behind `lrn/e1.py` to `lrn/e5.py` and their `docs/results_e*.md`. Each one's setup,
arms and decision rule were written here before it ran, and its outcome was added afterwards, failures
included. They were designed for a paper on self-training physical models, in preparation separately;
"the paper" and "the thesis" below refer to it.

## E1. The complexity crossover: when does a digital twin lose to self-training? (core)

The claim to test (thesis steps 2-4): as a system gains complexity its designed twin loses fidelity,
and past some point a model that trains itself on the system beats one trained on the twin.

Real systems have no ground truth for this, so we build one: **a richer simulator plays "reality"
and a designed simplification plays "the twin".** Both are ours, so every result has ground truth,
while the models only ever see what a real deployment would give them.

- **Reality at complexity c** (c = 0, 1, 2, 3): world v1 plus a growing set of effects the twin
  designer does not model, each with hidden, per-session parameters:
  1. belt speed that surges and stalls (a motor under varying load);
  2. friction patches along the belt (wear, spills);
  3. hand interventions: pushes and holds, with their own timing (already in the simulator as
     "kicks");
  4. object-object contact on a crowded belt;
  5. out-of-round objects that wobble and veer.

  c = 0 is world v1 itself. Each level adds effects.
- **Built (27 Sep 2026): `lrn/reality.py`.** A session is one installation: belt, floor, gravity,
  rails and friction are shared by all its trajectories, as on a real rig, and the hidden effects'
  parameters are drawn per session. Complexity levels, each adding to the one before:
  - c = 1, the machine: belt speed surges and stalls; friction patches along the belt;
  - c = 2, the objects: out-of-round spheres wobble and veer as they roll;
  - c = 3, people: an operator pushes objects back or holds them still, with a per-session habit.

  A **strength** multiplier (0 to 1.5) scales every effect continuously, for a smooth sweep; at
  strength 0 each level is exactly the installation's world v1 (tested). Object-object contact
  (effect 4) needs several bodies per trajectory and waits for a later version.
- **Calibration:** v3, trained on world v1, is the twin-trained model. Its ground-truth 0.5 s
  forecast error (median over 3 sessions; constant velocity in brackets):

  | strength | c = 1 | c = 2 | c = 3 |
  |---|---|---|---|
  | 0 | 6.2 (37) | 6.2 (37) | 6.2 (37) |
  | 0.25 | 10.1 (44) | 10.8 (45) | 11.6 (51) |
  | 0.5 | 14.6 (49) | 16.4 (51) | 18.2 (62) |
  | 1 | 21.3 (60) | 25.9 (65) | 29.4 (79) |
  | 1.5 | 26.1 (69) | 33.8 (76) | 37.5 (88) |

  The twin-trained model degrades smoothly, up to 6 times, as the unmodelled part grows. E1 sweeps
  strength at c = 3.
- **The twin:** world v1 with domain randomization over its own parameters. It is the careful
  designer's best effort, blind to the extra effects. A "partial twin" variant models some effects
  with misspecified parameters, to vary twin fidelity separately from system complexity.
- **Arms:**
  - A, twin-trained: supervised on the twin, with truth.
  - B, self-trained: only the reality's observations (noisy, 30 fps, no truth), a fixed budget of
    sessions.
  - C, structured: A's universal physics, plus a small system-specific part self-trained on
    reality (see E2 for which part).
  - D, oracle: supervised on reality with truth (the ceiling).
- **Measures:** ground-truth 0.5 s and 1 s forecast errors on held-out reality sessions, both from
  the same sessions and from new sessions (hidden parameters redrawn). Also the loop's surprise
  calibration (NIS), since a runtime model must know when it is wrong.
- **Predictions (the decision rule):**
  - At c = 0, A is at least as good as B (the LeRealityNet result, now with truth).
  - A's error grows faster with c than B's; the crossover complexity c* exists within c <= 3.
    If B never beats A, thesis step 4 is not supported in this form, and the paper says so.
  - C is at least as good as the better of A and B at every c (within the bootstrap interval),
    and transfers to new sessions at least as well as A.
- **Budget:** 4 complexity levels x 4 arms x 2 seeds, about 2-3 CPU hours per run on a laptop.
  About 3 days on a laptop, or under a day on the 4-GPU workstation.

- **Outcome (27 Sep 2026):** see `docs/results_e1.md`. Rules 1
  and 3 failed, rule 4 held, and there was no crossover because self-training won on its own system
  at every strength, its lead growing with complexity (2.2 to 7.3 mm). System-trained models do not
  transfer; anchored self-training beats the twin everywhere.

## E1b. How much observation does self-training need?

- **Why:** in E1, self-training on 4,000 observed trajectories beats the twin on its own system; on
  the real rig, 71 tracks did not beat the simulation-trained model. The post-hoc explanation: the
  twin pays for identifying each installation online, while self-training pays for learning it
  from observations, so self-training should need enough observations to win.
- **Design:** the self-trained arm of E1, with the observation budget per installation swept (30,
  100, 300 and 1,000 trajectories; 1,000 is E1's run), at strengths 0 and 1.5, 2 seeds; the same
  test sets as E1 (the same system). The twin is E1's.
- **Decision rule** (the prediction stated in the paper, section 5.3, adopted before the runs; both
  halves must hold):
  1. the twin wins at small budgets and self-training takes over at some budget (the crossover
     budget: the smallest budget where self-training's error is below the twin's with a paired
     interval below zero);
  2. the crossover budget is smaller at strength 1.5 than at strength 0.

  If self-training wins at every budget, or if the crossover budget does not fall with complexity,
  the post-hoc explanation is in trouble, and the paper says so.

- **Outcome (27 Sep 2026):** see `docs/results_e1b.md`. Half 1
  failed (at strength 1.5 self-training wins at the smallest budget, 30 per installation; at strength
  0 the twin wins at 30 and self-training takes over from 300); half 2 held (the crossover budget
  falls from 300 to 30 or fewer).

## E2. Structured self-training: what should a model be allowed to learn about itself?

LeRealityNet showed that naive self-training on one session hurts the median, while tuning one
noise scale helps; E1 showed that self-training anchored to the twin's data is never worse than the
twin. E2 maps the space between "adapt nothing" and "adapt everything".

- **Start and data:** every arm starts from the twin-trained model (v3) and adapts on observations
  only (no truth), with early stopping on held-out observations. The noise scale is tuned on
  held-out observations for every arm, as in E1, so "frozen" means weights frozen, noise tuned.
- **Arms, from the smallest adaptable part to the largest:**
  1. frozen (E1's twin);
  2. + the measurement noise (tuned jointly with the noise scale on held-out observations);
  3. output bias: the six biases of the output layer (a constant offset on the acceleration and its
     log sigma), everything else frozen;
  4. acceleration head: the output layer's acceleration rows, everything else frozen;
  5. all weights with an L2 anchor to the twin's weights (strength 1 or 100, chosen on held-out
     observations);
  6. all weights with a data anchor: the twin's simulated observations mixed into every batch
     (E1's anchored arm);
  7. all weights, free.
- **Settings:**
  - E1's reality at complexity 3, strength 1 (the middle of E1's range; the plan said complexity 2,
    changed before any E2 run to stay on E1's axis), 4 installations x 1,000 observed trajectories,
    2 seeds; tests on the same system and on new systems, against the truth;
  - the real LeRealityNet recordings (the fixed split; the other session as the transfer check).
    Arms already run on real data are reused (noise scale, measurement noise, acceleration head,
    free fine-tuning, co-training); arms 3 and 5 are new there.
- **Decision rule:** the smallest arm that beats the frozen model on the same system (paired interval
  below zero) and is not worse on new systems (paired interval not above zero). The prediction:
  small and structured, and the free arm the worst on transfer.

- **Outcome (27 Sep 2026):** see `docs/results_e2.md` and `results/e2_real_*.json`.
  E1's reality: the rule picks the measurement noise (-1.1 mm); free fine-tuning from the twin is the
  best specialist (-8.1 mm) without a significant transfer loss; the data anchor the best balance.
  Real recordings: no arm beats the frozen model, and transfer worsens with the size of the adapted
  part. Open: early stopping at a fixed noise scale favours models with a larger sigma (to fix).

### E2 rerun with the selection fixed (set before the rerun)

- **Fix:** early stopping tunes the noise scale for each candidate on the held-out observations (as
  the final evaluation does), instead of scoring every candidate at a fixed scale of 4.
- **Rerun:** the trained arms of both settings (output bias, acceleration head, L2 anchor 1 and 100,
  free; on the real recordings output bias, L2 anchor, free), same seeds, same rule.
- **What is reported:** (a) whether the rule's winner is unchanged (the measurement noise in E1's
  reality, none on the real recordings); (b) whether the free arm's same-system gain in E1's reality
  survives (paired interval below zero). The E2 results stay provisional until then.
- **Outcome (27 Sep 2026):** (a) the winner is unchanged in both settings; (b) the free arm's gain
  survives unchanged (-8.1 mm). See `docs/results_e2_fixed.md`.
- **Possible extension (not committed):** a per-installation latent arm (a few numbers per
  installation, learned from its observations), which the analysis points to as the missing rung.

## E1d. Does diversity, not labels, give system-trained models their generality?

E1 found that models trained on 4 installations, the oracle with truth included, are much worse
than the twin on new installations, and the paper says generality comes from diversity, not labels.
That is an inference; E1d tests it.

- **Design (fixed before the runs):** E1's self-trained and oracle arms at strength 1, trained on 16
  installations (sessions 0-15) with 250 observed trajectories each: the same total as E1's 4 x
  1,000. Tested on E1's 4 new installations (100-103) and on held-out trajectories of the training
  installations (75 each). 2 seeds.
- **Prediction:** both arms' new-system error falls by at least a third of its gap to the twin (E1:
  self 53.6, oracle 55.0, twin 39.1 mm at strength 1), with paired intervals against the E1 versions
  below zero. If it does not, the claim "generality comes from diversity" is not supported in this
  form.

- **Outcome (28 Sep 2026):** holds for both arms (oracle -10.5 mm, self-trained -2.4 mm on new
  systems, paired). See `docs/results_e1d.md`.

## E1c. Is the twin-trained model confidently wrong at runtime? (claim 4.3; no training)

- **Measure:** for every E1 model at its tuned noise scale, the loop's normalized innovation squared
  (NIS, the runtime surprise signal) on observed frames after settling: the share above the 99 %
  gate (11.345, 3 degrees of freedom; 1 % when calibrated) and the median (2.37 when calibrated), on
  the same and on new systems.
- **Prediction (set before computing):** the twin-trained model's exceedance rises with the
  strength of the unmodelled effects and exceeds the self-trained and anchored arms' on the same
  system at strength >= 1. If the twin's exceedance does not rise with strength, claim 4.3 is not
  supported in this form.

- **Outcome (27 Sep 2026):** the prediction fails at the tuned noise scales (every model is
  under-confident; the twin's exceedance falls with strength). Secondary: at its simulation noise
  scale the twin's exceedance rises from 6 % to 16 % with strength. See `results/e1c.json`.

### E2b. A per-installation memory (the missing rung; set before the run)

- **Arm:** the twin's weights frozen; each installation gets its own starting memory (the recurrent
  state a track starts from, 64 numbers, zero in the twin), learned from that installation's
  observations only. On a new installation the starting memory is zero, so the model is the twin
  there by construction.
- **Setting:** E2's (E1's reality, strength 1, 4 installations x 1,000 observed trajectories, 2 seeds,
  early stopping at each candidate's best noise scale).
- **Prediction:** it beats the frozen model on its own installations (paired interval below zero) and
  captures at least half of the free arm's same-system gain (-8.1 mm), that is -4.0 mm or better. If
  it gains less, a per-installation memory is not the missing rung in this form.

- **Outcome (28 Sep 2026):** fails; early stopping kept the zero memories for both seeds (the training
  likelihood improved, the held-out forecasts got worse). A starting state is overwritten within the
  settling frames; a per-step installation input is the untested alternative. See the `memory` arm of `lrn/e2.py`.

### E2c. A twin that reads the physics, and self-identifies it per installation (set before the runs)

The thesis says universal laws come from simulation and a system needs only a few parameters on top.
E1 attributed self-training's lead to the twin having to identify each installation's physics online.
E2c tests both at once.

- **Model:** v3's architecture trained on world v1 with the physical parameters as inputs (gravity,
  belt speed, friction, restitution, rolling resistance; "physics-given"), the same recipe as v3, 2
  seeds.
- **Arms, in E1's reality at strength 1** (the same test sets as E2):
  - true physics: each installation's actual parameter values (the ceiling for identification);
  - self-identified: the parameter values learned per installation from its observations only (5
    numbers per installation, read at every step; the weights frozen); on a new installation,
    identified from its held-out observations on arrival;
  - default: mid-range values, no identification.
- **Prediction:** self-identified physics beats v3 (the twin) on the training installations (paired
  interval below zero), captures at least half of the free arm's same-system gain (-4.0 mm or
  better), and beats v3 on new installations (paired interval below zero). If it does not, "a few
  parameters per system" is not what self-training learns in this reality.

- **Outcome (28 Sep 2026):** holds on all three (identified: -5.0 mm on the training installations,
  -4.5 on new ones; true physics -9.2 and -7.9, matching the oracle on its own systems). See
  `docs/results_e2c.md`.

### E2c on the real recordings (set before the run)

- **Arms:** the physics-given model (both seeds) with default parameters, and with its 5 parameters
  identified from the real training takes' observations (the fit takes; early stopping on the
  validation takes at each candidate's best noise scale; the weights frozen). v3 as the reference.
  Scored like every real result: the fixed split's 8 test takes, the noise scale tuned on the training
  takes, paired over tracks against v3; the other session (1 track) as an indication.
- **Prediction:** identified beats v3 on the test takes (paired interval below zero) and is not worse
  on the other session. If it does not, the controlled result does not carry over to this rig.

- **Outcome (28 Sep 2026):** fails. With default parameters the physics-given model is 10-12 mm worse
  than v3 on the real test takes; identification kept the defaults (seed 0) or found implausible values
  and got worse (seed 1). See `results/e2c_real*.json`.

### E2c on the real recordings with the parameters estimated directly (set before scoring)

- **Estimates, from the training takes only, never fitted through the model:** gravity 9.81 m/s^2
  (known); belt speed 0.165 m/s (the median of the tracks' median forward speed); restitution 0.22
  (the median ratio of lateral speed after and before 30 rail contacts, on takes whose rails are
  plausibly measured); rolling resistance 0.022 (the median deceleration of the speed relative to the
  belt, divided by g, over 29 relaxations). Sliding friction cannot be estimated at 30 fps (a slip
  resolves within one frame) and stays at the default 0.5.
- **Arm:** the physics-given model (both seeds) reading these values, nothing identified.
- **Prediction:** it beats v3 on the real test takes (paired interval below zero). The objects are
  irregular plastic balls (not fruit, as earlier notes said).
- **Outcome (28 Sep 2026):** fails; it ties v3 (41.2-42.8 against 38.2 mm, both intervals spanning
  zero), no better than the belt speed alone.

## E3. Continual self-training across sessions

A self-training model lives through many installations. It should get better at systems it has not
seen yet, without forgetting the simulated physics.

- **Setup (fixed before the runs):** 8 new installations (sessions 200-207) of E1's reality at
  complexity 3, strength 1, arrive one after another; each gives 300 observed trajectories (E1b: enough
  for self-training to pay), 100 held-out for early stopping and 200 with truth for testing. Early
  stopping uses the fixed selection (each candidate at its best noise scale). 2 seeds (the twin's
  seeds 0 and 1).
- **Arms:** frozen (the twin); continual free (fine-tune the previous model on each new session);
  continual anchored (the same with the twin's simulated observations mixed in); reset (fine-tune the
  twin on each session alone, no memory).
- **Measures after session k,** against the truth, the noise scale tuned on the evaluated session's
  held-out observations: the same session; the next, unseen session (forward transfer); the earlier
  sessions (backward transfer); the standard synthetic benchmark (forgetting the physics).
- **Decision rule** (sharpened before the runs from "forward transfer improves monotonically", which
  cannot be tested across different test sets): a continual scheme works if
  1. its forward error on the next session beats the frozen twin's (paired interval below zero) from
     the fourth session on;
  2. its forward gain over the twin, averaged over sessions 5-7, is larger than over sessions 1-3;
  3. its standard synthetic score stays within 5 % of the twin's.
  The prediction: the continual anchored arm meets all three; the continual free arm fails 3.

- **Outcome (28 Sep 2026):** no arm meets the rule; the prediction fails. The anchored arm gains about
  4 mm on the next unseen session from the first session on, but the gain does not grow, and its
  synthetic score is stable at 60-95 % above the twin's. Continual free self-training forgets
  progressively. See `docs/results_e3.md`.

## E4. Real data from other days, and a new shape: eggs (set before the runs)

The 25 September session (irregular plastic balls, hand-pushed) gave one session and a single
other-session track. The shared store holds clean single-object takes from other days, and a search
by colour and shape found a second kind of object: **brown eggs** (tan brown, about 5 x 4 cm, elongated:
principal-axis ratio 1.43 against 1.12 for a ball). Eggs are ellipsoids, which the simulator never
produces (boxes and spheres only), so they test both transfer across days and a shape outside the
training distribution.

- **Data (fixed before any model is scored):** the clean single-object egg takes (brown, at least 90
  object frames, horizontal extent at most 8 cm, travel at least 0.2 m): 16 Sep (60 takes), 17 Sep
  (14), 22 Sep (3), 23 Sep (45). **Split by day:** train on 16 Sep, validate on 17 Sep, test on 23 Sep;
  22 Sep is too small and is left out.
- **The same for the irregular plastic balls (added before any run):** their clean single-object
  takes (green, at least 90 object frames, horizontal extent at most 11 cm, travel at least 0.2 m):
  22 Sep (31 takes), 16 Sep (16), 23 Sep (63); train on 22 Sep, validate on 16 Sep, test on 23 Sep.
  Same arms and predictions.
- **Protocol:** the real-take benchmark's (benchmark linking, the noise scale tuned on the training
  day, the 0.5 s forecast against the next observation, paired over tracks). The models are told the
  object is a sphere (the closest shape they know).
- **Arms:** constant velocity; v3; v3 fine-tuned on the training day's observations with the twin's
  simulated observations mixed in (the data anchor); a model self-trained from scratch on the training
  day's observations only; the physics-given model with gravity 9.81 and each day's belt speed
  estimated directly from that day's tracks (the median forward speed).
- **Predictions** (from the paper's conclusions):
  1. v3 beats constant velocity on the test day (paired interval below zero);
  2. the model self-trained on another day does not beat v3's median on the test day (interval not
     below zero);
  3. the data-anchored fine-tune is not worse than v3 on the test day (interval not above zero);
  4. the physics-given model with the estimated belt speed ties or beats v3 (interval not above zero).

- **Outcome (29 Sep 2026):** eggs: predictions 1-2 fail, 3-4 hold (one self-trained seed beats v3 on
  the median); balls: 1 fails, 2-4 hold. v3 ties constant velocity on both clean single-object sets; the
  anchored and physics-given models are never worse than v3. See `docs/results_e4_eggs.md` and `docs/results_e4_balls.md`.

## E5. A hybrid process model: contacts applied explicitly (set before the runs, 1 Oct 2026)

An external reviewer argued that a network represents contact forces badly, because they
are singular (zero except at contact), and that smooth and singular forces should be handled
separately. The post-hoc split of E4's errors (`docs/results_contact_split.md`) agrees: the real-take
error sits in windows with an abrupt change, and the self-trained models win exactly there.

- **The hybrid:** the filter applies rail and support contacts explicitly, as the simulator does (the
  penetration mirrored, the normal velocity reversed, both scaled by the restitution; the impulse's
  uncertainty added to the velocity covariance). The network models what remains. Contact parameters
  per installation: rail and support restitution and two offsets (the rails' face and the support as
  the sensor sees them: on the real takes the objects' centres come 7-10 mm closer to the rails than
  the measured rail position allows, and sit 3-8 mm above the support).
- **Training:** v3's recipe (world v1, 20 k steps, 2 seeds) with the contact layer in the loop; in
  simulation the contacts use the scene's true restitution and no offsets.
- **On the real takes:** the contact parameters are identified on the training day by the observation
  likelihood, every weight frozen (initial restitution 0.3; the offsets start from the training day's
  tracks: the median of (the 20th-percentile height minus the radius) and of the closest approach to a
  rail). E4's days, protocol and test sets, both objects.
- **Arms:** constant velocity; v3; v3 with the contact layer and identified parameters (no retraining);
  the hybrid with identified parameters; the hybrid with identified parameters then the data-anchored
  fine-tune on the training day (E4's recipe). E4's self-trained models as the reference.
- **Scoring:** E4's errors split into the abrupt windows (smoothed observed acceleration above 1.5 m/s²
  in the 0.5 s window) and the rest, exactly as in the contact split; paired bootstrap over tracks.
  In simulation: the protocol-matched benchmark (spheres between rails, 30 fps, drift), with the true
  restitution given, split the same way on the truth.
- **Predictions:**
  1. (simulation) the hybrid beats v3 on the abrupt windows (both seeds, interval below zero) and is
     not worse on the rest (interval not above zero);
  2. (real, the main one) the hybrid with identified parameters beats v3 on the abrupt windows, on
     both objects, both seeds, and is not worse on the rest;
  3. it ties or beats E4's self-trained models on the abrupt windows (interval not above zero for at
     least one self-trained seed per object): the explicit contacts recover what self-training learned;
  4. the data-anchored fine-tune of the hybrid beats the hybrid on the abrupt windows (self-training
     still adds something beyond the explicit contacts);
  5. v3 with the contact layer (no retraining) beats v3 on the abrupt windows.
- **Decision:** if 2 holds, the hybrid is the next release candidate; if 2 fails on both objects, the
  explicit contact layer is dropped: the smooth/singular split may be right, but the real error is then
  in what the layer does not model (hands, objects meeting, segmentation jumps).

- **Outcome of prediction 1 (2 Oct 2026): fails.** On the protocol-matched benchmark the hybrid is
  worse than v3 on the abrupt windows (seed 1) and on the rest (both seeds, +2-3.5 mm). Diagnosis
  (post hoc): (a) the layer had no resting threshold, unlike the simulator, so a ball rolling on the belt
  bounced off it at every step; (b) independently, the hybrid networks are fragile at 30 fps: observed
  every model step (60 Hz) the hybrid ties v3 (5.5 vs 5.8 mm against the truth, no drift), observed
  every other step it is far worse (10.5 vs 5.9 mm), the error along the belt, with or without the
  layer at test time. v3, trained the same way, carries over to 30 fps.
- **E5b (set before the run, 2 Oct):** the hybrid retrained with the simulator's resting threshold
  (`train --contacts --contact-rest`), v3's recipe otherwise, 2 seeds; the same arms, scoring and
  predictions 1-4 (`v5hybr`). Also reported: each hybrid observed every step vs every other step, so
  the 30 fps fragility is measured, not assumed away. If the fragility remains, the hybrid's contact
  layer is kept only on top of v3 (prediction 5's arm), not as a retrained network.

- **Outcome of E5 and E5b (3 Oct 2026; `docs/results_e5.md`, `docs/results_e5b.md`).** E5b: predictions
  1-4 fail, 5 holds. The resting threshold fixed the 30 fps fragility (simulation: the hybrid ties v3 at
  30 fps). **The result splits by object.** Balls (spheres): both hybrid seeds halve v3's abrupt-window
  error (48 and 51 vs 99 and 105 mm) and tie or beat it on the rest, matching the self-trained models;
  the hybrid's anchored fine-tune (seed 1) is the best model on balls (41 / 15 mm). Eggs (elongated):
  the hybrid does not beat v3 on the abrupt windows and costs 9-11 mm on the rest; the contact layer on
  v3 helps the abrupt windows (-2 to -10 mm) but costs 3-11 mm on the rest; the self-trained models stay
  best (43-45 mm abrupt). **Decision:** prediction 2 needs both objects, so the hybrid is not the next
  release candidate. The contact layer is kept as an option for spherical objects; for other shapes it
  needs the body's orientation (the layer treats every body as a sphere of one radius), which is the
  next step if contacts are pursued.
- **Post hoc (22 Oct): v3 + contacts seed 0 on the balls' smooth motion (28 mm vs 17.5 for seed 1).**
  Not the noise scale (28-29 mm at every scale from 0.5 to 32) and not the identified parameters (both
  seeds' are nearly equal). On the balls' training day, switching off the resting threshold brings
  seed 0 back to 18-21 mm and leaves seed 1 unchanged (19 mm); the rails play no part; the extra error
  is along the belt (13 to 18 mm). v3 was never trained with the layer: the threshold clamps the
  filter's height and vertical velocity, which changes what its memory sees, and seed 0's memory
  copes worse. The hybrid trained with the threshold (v5hybr) shows no such cost (16.6 mm). So the
  layer is safest on a network trained with it.

## E6. Real tosses with ground truth: a twin, self-training and contacts that know the orientation (set before the runs, 18 Nov 2026)

Every real-data verdict so far was scored against noisy observations of a conveyor, with contacts mostly
sustained and objects that are not the simulator's. A public dataset gives what the rig cannot: the
ContactNets cube tosses (DAIR lab, University of Pennsylvania; github.com/DAIRLab/contact-nets,
BSD-3-Clause, not redistributed here). 570 tosses of a 10.48 cm acrylic cube onto a wooden table,
tracked with AprilTags at 148 Hz (position, orientation, velocity, angular velocity): about 3 bounces per
toss, then sliding or tumbling to rest, 0.5-3 s each. Only summary statistics were looked at before this
was written (lengths, launch ranges, bounces); no model has seen the tosses.

- **Data:** positions resampled to the model's 60 Hz by linear interpolation; observations = the
  tracked positions, assumed 1 mm std; the same tracked positions are the truth for scoring (the
  tracking is mocap-grade, so the errors measure dynamics, not the sensor). Split fixed now, by toss
  index i: test i % 7 == 0 (82 tosses), validation i % 7 == 1 (82), training the rest (406;
  counts corrected 18 Nov from 81 / 407 by the rule itself, before any model was trained).
- **Scoring:** the loop's forecast 0.1 s and 0.25 s ahead (6 and 15 steps; 0.25 s primary) from every
  observed step after 10 settling steps, against the tracked position; the noise scale tuned on the
  validation tosses per model; paired bootstrap over test tosses. **Impact windows:** forecast windows
  that contain a 148 Hz frame where the tracked velocity jumps by more than 0.25 m/s (a bounce or a
  tumble onto a face); the rest separately.
- **Arms:**
  1. constant velocity, and ballistic with g given (no contact);
  2. **v3** (the conveyor release, told a box of the cube's size, no rails): a generic twin;
  3. **the toss twin T** (2 seeds): v3's recipe trained on our simulator set up as a designer would for
     this rig: a box of the cube's size released 0.11-0.17 m above a still table at 0.6-1.4 m/s in any
     horizontal direction, spinning up to 4 rad/s, g = 9.81, restitution 0.125 and friction 0.18 (the
     values the dataset's authors identified for their analytic model). Our boxes do not tumble: the
     twin's built-in infidelity;
  4. **self-trained S** (2 seeds): trained from scratch on the training tosses' observations only (E4's
     recipe);
  5. **anchored A** (2 seeds): T fine-tuned on the training tosses with the twin's simulated
     observations mixed in (E4's recipe);
  6. **toss hybrid H** (2 seeds): T's recipe with E5b's contact layer in the loop (true restitution in
     simulation), its contact parameters identified on the training tosses: **H-flat**, the support
     contact at the cube's half-width (a box lying on a face, as in E5b), and **H-oriented**, the same
     network with the support contact at the cube's lowest corner given the last observed
     orientation (held fixed through a forecast), identified separately.
- **Predictions:**
  1. (the thesis on a real system with ground truth) S beats T at 0.25 s, both seeds of each (paired
     interval below zero);
  2. A beats T at 0.25 s (both seeds);
  3. (the open problem from E5b) H-oriented beats H-flat on the impact windows (both seeds) and is not
     worse on the rest;
  4. H-oriented ties or beats S on the impact windows (interval not above zero for at least one pair);
  5. (sanity) T beats v3 at 0.25 s.
- **Decision:** if 3 holds, orientation-aware contacts become the contact layer for non-spheres, and
  estimating orientation from the conveyor's point clouds is next; if 1 holds, it is the paper's
  cleanest real-data evidence; if 1 fails, the thesis needs a twin that tumbles before it can be tested
  this way.
- **Outcome of E6 (18 Nov 2026; `docs/results_e6.md`).** Predictions 1 and 3 fail; 2, 4 and 5 hold.
  At 0.25 s (median, mm): the toss twin 15.7 / 17.1, self-trained 19.3 / 29.5, anchored **12.0 / 13.1**,
  hybrid flat 16.3 / 13.8, hybrid oriented 19.9 / 17.5; v3 30.3 / 31.0; constant velocity 70.3.
  **The split is by motion.** Self-training is the best model at 0.1 s (3.2 / 3.6 mm vs 5.7 / 7.3 for
  the twin) and on the windows without an impact (11.5 / 14.9 vs 15.7 / 15.8), and the worst learned
  model on the impact windows (28.7 / 48.9 vs 15.7 / 20.1); 594 of the 1366 test forecasts hold an
  impact, so the twin wins overall (paired intervals +1.4 to +5.6 and +9.1 to +14.7 mm against
  self-training). The anchored fine-tune keeps both: best overall and on the rest (8.9 / 8.0), though
  worse than the twin on impacts (17.7 / 26.9 vs 15.7 / 20.1), better than the twin on both seeds (-5.4 to -1.6,
  -6.1 to -2.4). The orientation-aware support is worse than the flat one everywhere (impact +4.8 to
  +10.0 mm, rest +1.9 to +3.6); it still beats self-training on impacts. Identified restitutions
  0.10-0.20 (the dataset authors' 0.125). **Decision:** pure self-training does not beat a twin of
  the laws on a contact-dominated real system; the paper's claim is the anchored form (simulate the
  laws, adapt on the system), which holds here on both seeds with ground truth. Orientation-aware
  contacts are not adopted: holding the observed orientation through a 0.25 s forecast of a tumbling
  cube misplaces the lowest corner, and a fixed-sphere support with an identified offset does better;
  a contact model that predicts the orientation (a twin that tumbles) is the next step if pursued.
- **Rebuild check (19 Nov):** `python -m lrn.e6 twins --seed 0 --tag e6_twin_s0_rebuild`, run alone,
  gave weights bit-identical to E6's `e6_twin_s0` (trained with three other runs in parallel), with
  the same validation curve and kept step (20,000).

## E6b. How many real tosses does the anchored fine-tune need, and what does the simulated mix do? (set before the runs, 19 Nov 2026)

E6 found the twin fine-tuned on the 406 training tosses with simulated tosses mixed in (anchored) the
best model, and pure self-training worse than the twin. A deployment wants to know how few observed
throws are enough, and whether the mix is what keeps the twin's contacts.

- **Data and scoring:** E6's, unchanged (the same 82 test tosses, the noise scale tuned and early
  stopping on the same 82 validation tosses; only the training tosses vary). The budget counts training
  tosses only: the validation tosses are used for selection at every budget.
- **Subsets:** the first n training tosses by index (nested), n = 10, 25, 50, 100, 200, 406.
- **Arms** (seeds 0 and 1, each starting from E6's twin of that seed, E6's anchored recipe otherwise):
  **anchored n** at every n; **free n** (the same fine-tune without the simulated mix) at n = 25, 100
  and 406. The twins and E6's anchored arms are not retrained; anchored 406 is rerun as a check of
  the harness against E6 (it should reproduce E6's numbers).
- **Predictions:**
  1. anchored 50 beats the twin at 0.25 s, both seeds (paired interval below zero);
  2. anchoring never hurts: anchored 10 ties or beats the twin (interval not above zero), both seeds;
  3. the gain saturates: anchored 100's 0.25 s median is within 1 mm of anchored 406's, both seeds;
  4. the mix protects the contacts: free 406 is worse than anchored 406 on the impact windows (interval
     above zero), both seeds.
- **Decision:** if 1 and 3 hold, the recipe for a new rig is its twin plus 50-100 observed throws;
  if 4 holds, the simulated mix is part of the recipe, not an option; if 2 fails, a minimum budget
  must be stated.
- **Outcome of E6b (19 Nov 2026; `docs/results_e6b.md`).** Prediction 2 holds; 1, 3 and 4 fail. The
  harness reproduces E6 exactly (anchored 406: 12.0 / 13.1 mm, the same kept steps). **The budget is
  seed-dependent.** Seed 0 beats the twin from 25 tosses (12.2 mm, interval -4.7 to -2.2) and is flat
  after (11.3 at 100, 10.9 at 200, 12.0 at 406). Seed 1's fine-tune never beats its starting twin on
  the validation tosses at 10, 25 or 50 tosses (early stopping keeps step 0: 17.1 mm), then improves
  slowly (16.5 at 100, 14.4 at 200, 13.1 at 406; only 406's interval is below zero). Never worse than
  the twin: the selection falls back to it. **The mix does not protect the impacts.** Seed 0: free
  and anchored tie on the impact windows at every budget (intervals across zero) and free is better on
  the rest (9.8 vs 11.3 mm at 100; 10.5 vs 12.0 at 406). Seed 1: the free fine-tune never leaves the
  twin at any budget (kept step 0), so "free 406 s1" is the twin, better than anchored on the impact
  windows (20.1 vs 26.9 mm) and worse on the rest. **Where the gain is:** fine-tuning on the real tosses
  improves the windows without an impact (8-9 mm vs the twin's 16) and does not improve the impact
  windows (seed 0 ties the twin, seed 1 is worse). **Decision:** the recipe is not "a twin plus 50
  throws": the budget a seed needs varies by an order of magnitude, so a deployment should fine-tune
  with validation-based selection (which made small budgets safe here) and keep collecting; the mix is
  not needed for the contacts on this system and costs accuracy on smooth motion for seed 0. Post hoc
  question, not tested: with checkpoints every 250 steps, seed 1 may improve and overfit between
  checkpoints at small budgets.

## E7. A twin that tumbles (set before the runs, 19 Nov 2026)

E6's decision rule: the twin's built-in infidelity is that its boxes do not tumble; its next step is a
contact model that predicts the orientation. `toss.simulate_tumbling` is that twin: a solid cube of
the rig's size as a rigid body thrown in any orientation, spinning about any axis (1.5-6.5 rad/s, the
range the training tosses' launches show; median 3.8), onto a still table, contacts at its eight
corners by accumulated sequential impulses with the same restitution (0.125) and friction (0.18) as
E6's twin; the launch positions and velocities as E6's twin. Checked before any training (summary
statistics only, the training tosses): impacts per toss (a 60 Hz velocity jump above 0.25 m/s) 2.0
against 2.7 for the real tosses and 1.5 for E6's twin; time to rest 0.60 s (median) against 0.63 s
and 0.70 s; every simulated cube ends at rest on a face.

- **Data and scoring:** E6's, unchanged.
- **Arms** (seeds 0 and 1): **the tumbling twin T2**, v3's recipe (world v1 settings, 20k steps) on
  16,000 simulated tumbling tosses (validation 2,000; the same data for both seeds); **anchored T2**,
  E6's anchored recipe from T2 with simulated tumbling tosses mixed in. Compared against E6's rows (the
  twin T, self-trained S and anchored A), not retrained.
- **Predictions:**
  1. T2 beats T at 0.25 s, both seeds (paired interval below zero);
  2. T2 beats T on the impact windows, both seeds;
  3. anchored T2 beats anchored A at 0.25 s, both seeds;
  4. anchored T2 beats T2 at 0.25 s, both seeds (the system's observations still add to a better twin);
  5. T2 beats S at 0.25 s, both seeds.
- **Decision:** if 1 and 2 hold, a twin's contact geometry is worth building (fidelity where it
  matters, the laws); if 4 holds too, the recipe stays twin then anchoring, whatever the twin's
  quality; if 1 fails, the remaining twin error is not the tumbling and the identified-parameters route
  (E5b) is the one to pursue.
- **Outcome of E7 (19 Nov 2026; `docs/results_e7.md`).** All five predictions fail. **Seed 1 is a failed
  training:** its loss spiked from step 2,000 and was NaN from step 8,000; the checkpoint kept (step
  3,500, 0.43 mm on the simulated validation) is finite but 117 mm on the real tosses, worse than
  constant velocity; it is uninformative about tumbling (E6's twins, trained on boxes that do not
  tumble, never diverged). **Seed 0, the informative one, reverses the expected split:** overall it
  ties E6's twin (14.2 vs 15.7 mm, interval -3.1 to +0.1), it is better on the windows without an
  impact (10.3 vs 15.7, -7.0 to -4.1) and much worse on the impact windows (27.6 vs 15.7, +6.7 to
  +16.2). Fine-tuning on the real tosses does not move it (early stopping keeps step 0: 14.2 mm), so it
  stays behind E6's anchored model (12.0). **Reading:** a cube that tumbles in simulation predicts the
  real cube's motion between impacts better, but corner impulses with the authors' restitution and
  friction do not predict the real impacts; the twin's impact error is not the missing tumbling.
  **Decision (as set):** the contact parameters identified from the system's observations (E5b's
  route) are the one to pursue, not a richer twin.
- **Post hoc (19 Nov): seed 2, the same recipe.** It diverged too (loss spikes from step 5,500, stuck
  near 316 mm from step 7,000; stopped at step 10,000, keeping its best checkpoint, step 4,500, 0.34 mm
  simulated). Two of three seeds diverge: **v3's recipe (lr 2e-3) is unstable on tumbling data**, where
  E6's six twins on boxes that do not tumble never were. Its kept checkpoint on the real tosses: 24.7 mm
  (impact windows 46.7, the rest 15.0); anchored 20.9 mm (the rest 8.3, impacts unchanged 46.1). The
  same split as seed 0, larger: the early tumbling twins are worst at the impacts, and fine-tuning on
  the real tosses improves only the windows without one. A stable recipe (a lower learning rate, or
  skipping non-finite steps) is needed before a tumbling twin can be judged at its best; E7's
  conclusion on the impacts rests on seed 0, the one that trained to the end.

## E7b. The tumbling twin with a stable recipe (set before the runs, 1 Dec 2026)

E7's conclusion on the impacts rests on one seed: two of its three twins diverged on v3's recipe (lr
2e-3), although gradients are already clipped to norm 1. E7b trains the same twin with a recipe that
does not diverge, on three seeds, and asks again whether its impact error is the missing tumbling.

- **Recipe:** E7's, with two changes only. **lr 5e-4** instead of 2e-3 (same cosine schedule, 20k
  steps). **A guard against spikes:** a step is skipped (no update) when its loss or gradient is not
  finite or, from step 1,000, when its gradient norm before clipping is above 10 times the median of
  the last 200 steps' norms. The median counts skipped steps too, so a lasting change is followed and
  only an outlier is dropped. (A first version, without the 1,000-step start and counting only taken
  steps, froze the model at step 56 in a 600-step probe: the norm grows early in training. A
  2,000-step probe of the version above, on the simulated tosses only, trained normally (0.66 mm on the simulated validation at step 2,000 of a 2,000-step schedule, no step
  skipped; gradient norms before clipping 270-660, so clipping is always active).)
- **Data, scoring, anchored recipe:** E7's, unchanged; E6's 82 test tosses (their fourth use, after E6,
  E6b and E7). The twin is selected on simulated validation only; the anchored fine-tune on the
  validation tosses.
- **Arms** (seeds 0, 1 and 2): **the stable twin**, and **anchored stable** (E7's anchored recipe
  from it). The reference is E6's better twin (seed 0, 15.7 mm), the same for every seed.
- **Predictions:**
  1. the recipe trains every seed to step 20,000 without diverging: every evaluation finite, and none
     after step 2,000 above 3 times the best score so far;
  2. every stable twin reaches 0.40 mm or better on the simulated validation (E7's seed 0: 0.30);
  3. every stable twin beats E6's twin on the windows without an impact (paired interval below zero);
  4. every stable twin is worse than E6's twin on the impact windows (interval above zero): E7 seed 0's
     split, on three seeds;
  5. anchored stable beats its stable twin at 0.25 s, every seed.
- **Decision:** if 1 holds, the stable recipe is the default for tumbling data, and E7's seeds 1 and 2
  are recipe failures, not results. If 3 and 4 hold, E7's reading stands on three seeds: a tumbling
  twin is better between impacts and worse at them, so the twin's impact error is not the missing
  tumbling, and the next step is an impact-specific one (E8). If 4 fails, E7's impact conclusion was
  seed 0's, and the tumbling twin is reopened as the route to the impacts. If 5 holds, the recipe stays
  twin then anchoring; if it fails again, real tosses do not improve a tumbling twin, and that is
  reported as it is.

- **Outcome of E7b (2 Dec 2026; `docs/results_e7b.md`).** Predictions 1, 2, 4 and 5 hold; 3 fails.
  **The recipe is stable:** all three seeds train to step 20,000 (0.33-0.34 mm on the simulated
  validation, kept at steps 18,000-20,000); the guard skipped 138 steps on seed 1, all before step
  6,000, and none on seeds 0 and 2. E7's seeds 1 and 2 were recipe failures. **At impacts the tumbling
  twin is worse than E6's twin on every seed** (24.6, 29.5 and 21.1 mm against 15.7; intervals +4.7 to
  +15.3, +8.0 to +20.5, +2.2 to +8.6). **Between impacts it is better on two seeds of three** (12.8 and
  13.9 against 15.7; seed 0 ties, 15.5, interval -1.9 to +1.1), so 3 fails on seed 0. **The real tosses
  now improve the tumbling twin a lot** (8.0, 10.5 and 9.0 mm at 0.25 s against 17.7, 17.2 and 15.8;
  E7's fine-tune never left its start). **Not predicted:** anchored stable is the best model on the real
  tosses so far. Against E6's anchored seed 0 (12.0 mm), its intervals are -5.8 to -2.6, -3.6 to +0.1
  and -5.1 to -1.6. The gain is between impacts (4.7-6.6 against 8.9 mm). At impacts it is 16.3, 21.5
  and 16.4 mm, still not below E6's twin (15.7).
  **Reading:** E7's impact conclusion now stands on three seeds. Corner impulses with the authors'
  restitution and friction mispredict the real impacts, and fine-tuning on the tosses does not repair
  them. Between impacts, a twin that tumbles is the better start, once its recipe is stable.
  **Decision (as set, with 3 failing on one seed only):** the stable recipe is the default for
  tumbling data. Twin then anchoring stays the recipe, now from the tumbling twin. The impacts need an
  impact-specific step (E8), not a richer twin.

## E8. The impacts, with the orientation observed (set before the runs, 2 Dec 2026)

E7b left the impacts where E6 found them: every learned model is at 16-30 mm on the impact windows,
the first twin at 15.7. E7b's decision asked for an impact-specific step. A diagnostic on the training
and validation tosses only (`python -m lrn.e8 diag`; no test toss read) decides which one. It starts
the tumbling simulator from the tracked state (position, orientation, velocity and spin, as the
dataset gives them, interpolated to the anchor's time) at 60 Hz anchors and scores its position
0.25 s later.

- **The diagnostic (training tosses; validation in brackets).** With the rig's restitution and
  friction (0.125, 0.18), the simulator is at 8.8 mm on the impact windows (8.7), against 76.8 for
  constant velocity. The parameters are already about the best at impacts: over restitution 0-0.7 and friction
  0.1-0.5, the best is 8.7 mm (restitution 0, friction 0.18); restitution from 0 to 0.4 moves it by
  1.2 mm at most. Friction matters between impacts (0.22: 3.0 mm against 10.3), not at them. **What it loses without the
  state:** with a random orientation it is at 16.5-17.3 mm (16.1-16.7); without the spin, at 10.2
  (9.7). So the orientation is worth about 8 mm at impacts and the spin about 1. Scored as E6 scores
  (every anchor after the warm-up), on the validation tosses, it is at 7.8 mm on the impact windows
  and 11.2 elsewhere: friction, not the state, limits it between impacts, where E7b's anchored models
  are at 5-7 mm. **Reading:** the learned models, which see only the centre,
  sit where the simulator does without the orientation. The impact error is mostly missing
  information, not a wrong law and not wrong parameters. Identifying contact parameters (E5b's route,
  E7's decision) would not help at impacts.
- **The change:** the twin reads the orientation the tracker observes. It is one feature, the same in
  simulation and on the rig: **where the cube will touch**, the offset from its centre to its lowest
  corners (a softmin over the eight corners' heights, temperature 2 mm, in the world frame, divided
  by the half-width; 3 numbers). It does not change under the cube's symmetries, and it is continuous
  (face down: the face's centre; on an edge: the edge's middle). LatentNet reads it in its memory
  update and in its head, from the last observation, held through a forecast as E6's `r_support` was.
  The spin is not given (1 mm in the diagnostic).
- **Arms** (seeds 0, 1 and 2): **the oriented twin O**, E7b's stable tumbling twin and recipe (the same
  simulated tosses, lr 5e-4, the guard) with the orientation feature; **anchored O**, E7b's anchored
  recipe from O with the tracked orientation. Compared against E7b's rows (stable twin and anchored
  stable, the same seed) and E6's twin (seed 0, 15.7 mm), not retrained.
- **A reference, not a model:** **R, the laws given the tracked state**: the tumbling simulator with
  the rig's parameters, started at every scored anchor from the dataset's tracked state. It is
  hand-written physics with the full state, so it is never shipped (the rule that moved v5 off main).
  The dataset's velocities and spins are processed and may use later frames, so R may also be
  slightly optimistic. It measures what the state is worth, on the same windows as the models.
- **Data and scoring:** E6's, unchanged. The test tosses' fifth use (E6, E6b, E7, E7b); the dataset
  has no other held-out tosses.
- **Predictions:**
  1. O beats the stable tumbling twin of the same seed on the impact windows, every seed;
  2. anchored O beats anchored stable of the same seed on the impact windows, every seed;
  3. anchored O beats anchored stable of the same seed at 0.25 s, every seed;
  4. anchored O beats E6's twin on the impact windows, every seed (the first learned model below
     15.7 mm at impacts);
  5. R beats anchored O on the impact windows, every seed (the state is worth more than the model
     takes from it).
- **Decision:** if 1-4 hold, the missing input was the orientation: the toss models read it, and the
  README's point 5 says so. If 1 fails, the model does not use the orientation as given, though the
  diagnostic shows it carries the information: the next step is the feature or where the model reads
  it, not the twin. If 5 fails, the learned model has caught up with the laws given the state, and
  the impacts are done at this horizon. Whatever the outcome, R is a reference row only.

- **Outcome of E8 (2 Dec 2026; `docs/results_e8.md`).** Predictions 1 and 5 hold; 2, 3 and 4 fail.
  **The twin uses the orientation:** at impacts the oriented twin beats the stable tumbling twin on
  every seed (16.1, 21.1 and 17.6 mm against 24.6, 29.5 and 21.1; intervals -14.4 to -4.8, -15.2 to
  -2.2, -5.7 to -1.4). All three trained to the end (0.31-0.33 mm simulated; 70 steps skipped on seed
  2). **Fine-tuning on the real tosses erases most of that gain:** anchored oriented is at 15.3, 16.6
  and 15.7 mm at impacts, against 16.3, 21.5 and 16.4 for anchored stable; only seed 1's interval is
  below zero (-7.4 to -1.7). Overall it ties anchored stable (8.8, 10.0, 8.7 against 8.0, 10.5, 9.0),
  and it ties E6's twin at impacts (15.7) on every seed. **R is at 7.4 mm at impacts** (9.8 overall,
  11.7 between impacts), 6-11 mm better than every anchored oriented model.
  **Reading:** the orientation is information the model takes, but not enough of it. Every fine-tuned
  model so far lands at 15-17 mm at impacts (E6's 17.7, E7b's 16.3-21.5, E8's 15.3-16.6), whatever the
  twin it starts from. The diagnostic's simulator with the orientation and no spin was at 10.2 mm on
  the training tosses, so the held orientation carries enough for about 10 mm; the model reaches 15-17.
  The gap is in how the model turns the orientation into an impact, not in what it sees.
  **Decision:** the rule set did not foresee 1 holding while 2-4 fail. As it is: the oriented twin is
  a better start at impacts, not a better fine-tuned model, so the toss models do not change. R stays
  a reference. The impacts remain open at about 15 mm, against 7.4 for the laws given the state; a next
  step would have to change how the model predicts the contact itself, not its inputs.

## Order

E1 first (it decides whether the central claim stands), then E2 on its best setting, then E3. E4
depends on getting the September recordings back.
