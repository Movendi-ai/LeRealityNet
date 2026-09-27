# Outline

**Working title:** *Simulate the laws, learn the system: why physical AI should train itself.*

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
  - Evidence needed: E1.
- **Claim 4.3:** at runtime, a model trained on a low-fidelity twin is confidently wrong.
  - Evidence (partial): on real takes, v3 needs its own process noise scaled 4 times up (noise
    scale 8 against 2 in simulation). In E1's twin arm, the needed noise scale grows from 8 to 64
    with the unmodelled part (preliminary).
  - Evidence needed: E1's surprise calibration (the share of innovations outside the gate).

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
- **Claim 5.4 (hypothesis):** past a complexity c*, self-training beats the twin. Evidence
  needed: E1.

## 6. Structured self-training: the ideal model

- **Principle:** the laws come from simulation and are anchored; the system is learned from
  itself, in a small, separate part; the boundary is enforced by the architecture. The structured
  model inherits the twin's zero variance on `f_L` and self-training's zero bias on `f_S`.
- **Evidence so far:** tuning one noise scale on real data is the only adaptation that helped in
  LeRealityNet.
- **Design space and test:** E2 (which part to adapt) and E3 (continual, across sessions).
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
