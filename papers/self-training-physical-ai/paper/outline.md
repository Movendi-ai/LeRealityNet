# Outline

**Title** (15 Dec 2026): *Reality Models should learn the laws in simulation and their system from its own observations. Evidence from LeRealityNet, an open testbed.*

**Type:** a position paper with evidence: a real-data study (LeRealityNet) and a controlled
simulation study (E1-E3) that the position predicts.

**One-sentence claim:** synthetic data is the right teacher for universal physics and the wrong one
for complex systems. An ideal physical AI model learns the laws from simulation and the system from
itself, and keeps the two apart.

## 1. Introduction

- Physical AI (robots, industrial perception, world models) is trained more and more on synthetic
  data, and the default plan for a complex installation is a digital twin.
- Two questions are usually settled by assumption: what synthetic data is good for, and what real
  data should be used for.
- Our position, in one line each:
  - simulate the laws;
  - distrust the twin;
  - learn the system from the system;
  - structure the model so these three live together.
- Contributions:
  1. the position, stated as testable claims;
  2. real-data evidence on a small open testbed;
  3. a controlled test of the crossover between twin-training and self-training;
  4. a recipe for structured self-training.

## 2. Two kinds of physical knowledge

- **The laws:** gravity, contact, friction, rolling, restitution. They are universal, few in
  parameters, and well understood; they can be simulated separately and exactly, in the setup best
  for training (coverage, labels, volume).
- **The system:** the particular machine, its wear, its operators, the interactions nobody
  wrote down. It is specific, high-dimensional, drifting, and known only by observing it.
- A learned physical model needs both. The question is where each should come from.
- Formal handle: `a = f_L(s; θ_L) + f_S(s, t; θ_S)`, the laws with few parameters plus the system
  with many. Each data source is a statement about which part it can teach.
- Operational test of the boundary: laws transfer to another installation or day; the system does
  not.

## 3. Synthetic data for the laws

- **Claim 3.1:** a model trained on simulation of the right laws beats models trained on real data
  of one system at the typical forecast, and transfers better.
  - Evidence: LeRealityNet. The simulation-trained model has a median of 38-42 mm and 26-40 mm on
    another session; the real-trained arms get 36-55 mm and 47-122 mm.
- **Claim 3.2:** breadth and volume of synthetic data matter, beyond matching the deployment.
  - Evidence: training on deployment scenes only does not help; a quarter or a sixteenth of the data
    hurts on real takes while synthetic benchmarks miss it.
- **Claim 3.3:** to *validate*, cut synthetic data to the deployment's objects.
  - Evidence: rank correlation with real performance is +0.48 for the standard benchmark and +0.83
    matched; the objects carry most of it.
- Synthesis: validate narrow, train broad.

## 4. The limits of synthetic data: complexity and the digital twin

- **Claim 4.1:** a simulator missing the dominant physics trains a model worse than no model.
  - Evidence: the older simulator (no rolling, no rails) gives 57-69 mm, against 51.5 mm for
    constant velocity.
- **Claim 4.2 (hypothesis):** the fidelity of a designed twin decreases with the system's
  complexity. Every unmodelled interaction is a systematic, confident error.
  - Argument: a twin-trained model's error has a floor, roughly `‖f_S − f̂_S‖`, a bias that more
    twin data cannot shrink. Design effort scales with the parts (up to K² couplings);
    identification needs data from the system anyway; the errors are systematic.
  - Evidence (E1): the twin's error triples with the unmodelled part (16 to 47 mm); the oracle's
    headroom over it grows from 6.7 to 15.2 mm.
- **Claim 4.3:** at runtime, a model trained on a low-fidelity twin is confidently wrong.
  - Evidence: on real takes, v3 needs its own process noise scaled 4 times up (noise scale 8
    against 2 in simulation). In E1 the twin's needed noise scale grows 8, 32, 64, 64 with the
    unmodelled part, while every system-trained model stays at 2-16 with no trend.
  - E1c (27 Sep 2026): the pre-registered form failed. At each model's tuned noise scale every model
    is under-confident (median NIS 0.1-0.2 vs 2.37 calibrated) and the twin's exceedance falls with
    strength (1.3 % to 0 %). Secondary: the twin trusted as designed (noise scale 2) exceeds the 99 %
    gate 6.0-11.6 % (6.8-16.4 % with the true R), rising with strength: confidently wrong as designed;
    tuning one number removes it and overshoots, because it is tuned for accuracy. Specialists are
    over-confident on new systems (3-9 %). Claim restated in section 4.2 accordingly.

## 5. The system as its own teacher

- **Claim 5.1:** a predict-observe-compare-correct loop is already a self-supervised learner. The
  observation it did not predict is the training signal, with no labels.
- **Claim 5.2:** self-supervision on the system learns what no twin contains, fast.
  - Evidence: a model trained on 5 unlabelled recordings matches the simulation model's median
    and beats its tail within a few hundred steps.
- **Claim 5.3:** unstructured self-training learns the session, not the laws. It fits the latest
  data and forgets physics. Mechanism: it must learn `f_L` and `f_S` from the same few
  observations and cannot tell them apart; without truth, measurement drift and motion are not
  identifiable; the likelihood rewards widening the tail.
  - Evidence: every unstructured arm made the median worse and transferred worse; more weight on
    real data made it worse.
- **Claim 5.4, revised by E1:** the pre-registered claim (past a complexity c*, self-training beats
  the twin) failed: in E1, self-training beats the twin on its own system at every complexity, even
  at none (2.2 mm at strength 0, 7.3 mm at 1.5). Post-hoc explanation: the twin must identify each
  installation's values online (section 2 now counts those values as system knowledge). Revised
  claim: the crossover lives in the observation budget (the real rig's 71 tracks tied; E1's 4,000
  trajectories won). E1b tested it with a rule fixed in advance: the crossover budget falls with
  complexity (300 trajectories, 15 min of motion per installation, at strength 0; 30 or fewer at
  1.5): holds. The twin wins at small budgets: holds at strength 0, fails at 1.5 (self-training
  already wins at 30, the smallest budget; the pooled median disagrees there, 48.1 against 47.4 mm).
- **Claim 5.5 (E1):** a system-trained model is a specialist. Self-trained and even oracle models
  are 53-66 mm on new installations against the twin's 12-48 mm. E1d (prediction held): with 16
  installations instead of 4 (same total), the oracle reaches 41.4 mm on new systems (twin 39.1;
  paired -10.5 mm), the self-trained model 46.6 (-2.4, one seed n.s.); both lose specialization.

## 6. Structured self-training: the ideal model

- **Principle:** the laws come from simulation and are anchored; the system is learned from
  itself, in a small, separate part; the boundary is enforced by the architecture. The structured
  model inherits the twin's zero variance on `f_L` and self-training's zero bias on `f_S`.
- **Evidence so far:** tuning one noise scale on real data is the only adaptation that helped in
  LeRealityNet. In E1 the anchored arm is the only one never worse than the twin, on its own system
  (1.4-5.5 mm better) or on new ones (up to 5.1 mm better, growing with complexity), but it trails
  the free specialist on its own system by 1.2-2.3 mm: the structure must allow more specialization,
  most simply a per-installation latent for the laws' parameter values.
- **Design space and test:** E2 (which part to adapt) and E3 (continual, across sessions).
- **E2 outcome (27 Sep 2026):** in E1's reality (1,000 trajectories per installation) the rule picks
  the measurement noise (-1.1 mm, transfer unchanged); free fine-tuning from the twin is the best
  specialist (-8.1 mm) and transfers only slightly worse (pooled 43.7 vs 39.1 mm, paired +0.7 n.s.);
  anchors buy about 3 mm on new systems. On the real rig (71 tracks) no arm beats frozen and transfer
  worsens with the adapted part (26 -> 104-118 mm). Post-hoc synthesis: the adaptable part should grow
  with the observation budget. Flaw to fix: early stopping at a fixed noise scale (4 vs v3's 8);
  E2 rerun pending.
- **Relation to existing ideas:** residual physics, simulators augmented by learned components,
  system identification, test-time adaptation, world models trained on video.

## 7. Limits and open questions

- One rig, one real session for training, small data; the complex-system claims rest on E1's
  simulated reality, which is itself designed (a twin of a kind).
- Safety: a self-training system must know when it is surprised and not learn from anomalies.
- Where the boundary between laws and system sits is itself a design choice.

## 8. Conclusion

Simulate the laws, validate on the deployment's objects, and let the system teach the model the
rest, through a structure that keeps the laws intact.

## Outcomes added 28 Sep 2026

- **E2b (prediction failed):** a per-installation starting memory adds nothing; early stopping kept
  the zero memories, the arm is the frozen twin. A per-step installation input (context vector)
  remains untested.
- **E3 (prediction failed, no arm meets the rule):** anchored continual self-training beats the twin
  on the next installation after six of seven (2-6 mm) but does not compound, and its synthetic score
  drifts to 1.6-2 times the twin's; free forgets progressively (23 to 48 mm); reset carries nothing
  forward. Caveat: the installations share little unmodelled structure. Paper: mixing simulation
  into adaptation slows forgetting but does not stop it; the laws need a harder boundary.
- **E2c (prediction held; now the lead result of section 6):** v3's architecture trained in simulation
  with the 5 physical parameters as inputs. With the parameters identified from observations (weights
  frozen): -5.0 mm on the installations learned, -4.5 on new ones, better on both at once than any
  other self-training. With the true parameters it matches the oracle on its own installations
  (27.7 vs 27.2 mm) and keeps it on new ones (27.2 vs the oracle's 55.0). Reading: in this reality
  what the twin lacked was mostly identification, not missing physics; the bias term of eq. (2) is
  small here: the reality's systematic structure (patches, the operator's reach) is worth about
  0.5 mm, measured at strength 1 only.
- **E2c on the real recordings (prediction failed):** the physics-given model loses to v3 before
  identification matters (48.8 and 50.4 mm with defaults against 38.2); identification kept the
  defaults (s0) or found implausible values (s1, 54.2 mm); post hoc, gravity fixed gains ~1.5 mm.
  The recipe needs identifiable (or measured) parameters; 31 short hand-disturbed tracks are not
  enough. Stated in the abstract, section 6.2, the limits and the conclusion.

- **E4, other days and a second object (predictions 1 failed for both objects; 2 failed for the
  egg-shaped objects, held for the balls; 3 and 4 held for both):** clean single-object takes selected
  by colour and size, split by day, test on 23 Sep. On clean tracks with a steady belt v3 ties
  constant velocity (31.6 vs 32.8 mm, 18.4 vs 17.6); post hoc, its 25 Sep advantage came from the
  disturbed motion. The data-anchored fine-tune is never worse than v3 and significantly better for
  one seed of each object; the physics-given model (gravity 9.81, defaults, each day's belt speed)
  ties v3 on both. Self-training alone depends on the seed (eggs s1 -3.0 to -9.3 mm; balls s1 +0.7 to
  +4.3). The test day's belt speed was estimated from the scored tracks; rerun with it held out (first third
  of the test day's takes, scored on the rest, 258a013): unchanged, physics-given still ties v3 and v3
  still ties constant velocity. Paper: new section
  3.4 (table 2); finding 1, the abstract, sections 3.2, 5, 5.2, 6.2, 6.3, the limits and the
  conclusion qualified. The second object is described as "brown, egg-shaped" until Luc confirms.
