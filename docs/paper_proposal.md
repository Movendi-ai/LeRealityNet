# Paper proposal: does synthetic validation predict real performance for learned physical models?

*Working title: **"Validate narrow, train broad: when synthetic benchmarks predict real performance
for learned physical models."** Draft, 27 Sep 2026. The numbers are available in
[results_sim2real.md](results_sim2real.md) and the summary in [sim2real.md](sim2real.md).*

## Draft abstract

Physical AI is increasingly trained and selected on synthetic data, on the assumption that a
model's synthetic score predicts its real one. Here we test that assumption on a small, fully open
testbed: simple learned process models that forecast objects on a conveyor inside a Kalman loop. The
models are trained in simulation, on unlabelled real recordings, or on both, and then evaluated on real recordings from a four-camera rig.

Across 25 models never trained on real data, the standard synthetic benchmark ranks them only
weakly the way the real test does (Spearman rho 0.48 [0.12, 0.74]), and it inverts whole
architecture families. A benchmark matched to deployment ranks them well (0.83 [0.60, 0.93]). An ablation shows
that the gain comes mostly from evaluating on the deployment's objects, not from matching the
sensor, the camera rate or the closed loop, and that ground truth is not needed.

Training tells the opposite story: restricting training to the deployment's scenes does not help,
and less synthetic data hurts on real recordings, a loss that both synthetic benchmarks miss. Unlabelled
real data from a single session, whether used alone, for fine-tuning, or co-trained from scratch,
improves the error tail but never improves the median; and it transfers worse to another session. A real-only
model learns a session prior within a few hundred steps, here as well from 5 recordings as from 11.

We conclude this: validate narrow, train broad, and use the little real data you have to check the
synthetic benchmark and to tune a handful of numbers rather than to train. Code, simulator, models
and harnesses are available in this project and open.

## Motivation

Physical AI systems (robots, warehouse perception, world models) are increasingly trained on
synthetic data, because real data with ground truth is expensive or impossible to get. Two questions
decide whether that works, and they are usually answered by assumption:

1. **Does a model's score on the synthetic benchmark predict its score in the real world?** If it
   does not, every design decision taken on the synthetic benchmark (architecture, training recipe,
   checkpoint) is taken blind.
2. **What does real data add, and in what form?** Real recordings rarely come with ground truth.
   They can be used to train (self-supervised), to adapt a synthetic model, to tune a few numbers,
   or only to test.

LeRealityNet is a small-enough test bed to answer both questions with controlled experiments on a
laptop: one task (tracking and forecasting objects on a conveyor from fused stereo point clouds),
a transparent simulator, a family of learned process models trained inside a Kalman loop, and real
recordings from a four-camera rig with a held-out test split fixed before any training.

## Findings so far (as of 27 Sep 2026)

1. **The standard synthetic benchmark ranks models only weakly the way reality does; a matched
   one ranks them well.** Over 25 models never trained on real data: Spearman rho +0.48 [+0.12,
   +0.74] for the standard benchmark, +0.83 [+0.60, +0.93] for the protocol-matched one. The standard benchmark
   ranks whole architecture families backwards.
2. **What makes a synthetic benchmark predictive is the deployment's objects.** Cutting the
   standard benchmark to spheres alone (the real objects are irregular balls) gives +0.74. The scene,
   the sensor model, the camera rate and the closed loop add little on top, and ground truth is not
   needed (scoring against observations ranks the same).
3. **Validate narrow, train broad.** Training on the deployment's scenes only does not help. A
   quarter of the synthetic data hurts on real takes (significantly for 2 of 3 seeds; a 16th
   hurts in both seeds), although both synthetic benchmarks miss it. Synthetic validation is blind to training-data diversity.
4. **Unlabelled real data from one session teaches that session.** Every way of training on real
   takes (real only, fine-tuning, co-training from scratch) improves the tail (p90) and none the
   median. All transfer worse to another session. Real-only models reach their best within a few
   hundred steps, with 5 takes as well as 11: a session prior, not physics. Only the simulation-
   trained model transfers (26-40 mm out of session, against 45-122 mm for every real-data arm).
5. **The adaptation that works with little real data is one number:** the filter's noise scale,
   tuned on real training takes.

## Research questions

- **RQ1 (predictivity).** Across many models, how well does the standard synthetic benchmark rank
  them the way the real test does (Spearman's rank correlation, as in Kadian et al.'s sim-to-real
  correlation coefficient)?
- **RQ2 (what makes a synthetic benchmark predictive).** Does a synthetic benchmark that copies the
  deployment protocol (the camera rate, a sensor model fitted to measured real statistics, the
  closed loop, scoring against observations rather than truth) predict better than the standard
  open-loop, ground-truth one?
- **RQ3 (where real data helps).** Holding the architecture fixed, how do these compare on held-out
  real recordings: synthetic only; real only (self-supervised, no labels); synthetic then real
  (fine-tuning); synthetic and real together (co-training); synthetic with a realistic sensor
  model; synthetic with one number tuned on real data?
- **RQ4 (how much synthetic data).** How does real performance scale with the amount of synthetic
  training data?

## Experimental design (defined and fixed before the results)

- **Task and metric.** 0.5s forecast of an object's centre, from the loop's state at every settled
  frame, compared with the observation that then arrives (no ground truth on real data). The real
  test set is 8 of the 24 recorded takes (every third by name, fixed before any training), 25 clean
  single-object tracks; an out-of-session recording (another day, a moved rig...) is reported
  separately.
- **Models.** One architecture family (a small recurrent latent process model, about 60k parameters)
  trained in the loop by a Gaussian likelihood, plus earlier architectures (window MLP, residual on
  a parabola) and baselines (constant velocity). Every model gets its noise scale tuned the same way
  on training data.
- **Arms (RQ3, RQ4):**

  | arm | synthetic data | real data |
  |---|---|---|
  | sim only (world v0, older simulator) | 16k trajectories | - |
  | sim only (world v1: rotation, rails) | 16k | - |
  | sim only, less data | 1k / 4k | - |
  | sim, matched sensor | 16k, observed with the real rig's noise, drift and rate | - |
  | real only | - | 11 training takes, self-supervised |
  | sim, then real | 16k | fine-tuned on the training takes |
  | sim + real (co-trained, from scratch) | 16k | self-supervised, weight 0.5 and 2 |
  | sim, deployment scenes only | 16k spheres between rails | - |
  | real only, fewer takes | - | 5 training takes |

  Checkpoints trained with real data are selected on 5 real validation takes (never the test
  takes), among those within 5 % of the best synthetic validation score.
- **Decision rules.** A new model replaces the current one only if 1.its real test median is better
  with a paired bootstrap interval (over tracks) excluding zero, and 2.its synthetic benchmark score
  is no more than 5 % worse.

## Expected contributions

1. A measured answer, on a real task, to "does the synthetic benchmark rank models the way reality
   does?" and which properties of the benchmark make it predictive.
2. A controlled comparison of the ways to use unlabelled real recordings with a synthetic training
   pipeline, including the negative results (what did not help? and why?)
3. An open, laptop-scale testbed (simulator, loop, models, real recording format, harnesses) that
   universities and labs are invited to extend: new models, new simulators, new real data in the same format.

## Related work (to expand)

- **Reality gap and domain randomization:** Jakobi et al. 1995 (noise and the reality gap in
  evolutionary robotics); Tobin et al. 2017 (domain randomization); system identification versus
  randomization for sim-to-real transfer.
- **Sim-to-real predictivity:** Kadian et al. 2020 ("Sim2Real predictivity", the sim-to-real
  correlation coefficient in embodied navigation), the closest methodological precedent; this work
  applies the question to learned dynamics and asks what makes a benchmark predictive.
- **Learned physical simulators:** interaction networks (Battaglia et al. 2016); graph network
  simulators (Sanchez-Gonzalez et al. 2020); world foundation models for physical AI.
- **Learning inside a filter:** backprop Kalman filters (Haarnoja et al. 2016); KalmanNet (Revach
  et al. 2022). Here the process model is trained through the filter it runs in, on synthetic
  truth and on real observations alone.

## Limits to state up front

- One task, one rig, one site; 24 + 1 real takes; objects are round fruit-like plastic balls.
- No real ground truth: the real score uses the next observation, therefore measurement drift is part of
  the error. A marker or a second sensor would separate the two.
- The protocol-matched benchmark's sensor model is fitted on the same session's training takes (no
  test takes), which is legitimate but favours this session.

## Plan to submission

1. More real data (the 16-23 September Movendi research takes, 243 clean single-object recordings) to tighten the
   intervals and test RQ3 at 10x the real data.
2. Ground truth on a subset (a tracked marker), to split forecast error from measurement drift.
3. A second simulator (a physics engine, same scenes) to test RQ1 across simulators, not only
   across models.
4. Target venue: a robot learning or physical AI venue (CoRL, RA-L, or an ICRA workshop first).
