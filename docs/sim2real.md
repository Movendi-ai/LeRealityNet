# Synthetic data, real takes: what predicts, what helps

*27 Sep 2026. The full table and figure are in [results_sim2real.md](results_sim2real.md)
(`python -m lrn.sim2real`), and the paper proposal built on these results is in
[paper_proposal.md](paper_proposal.md).*

## Setup

- **Task:** forecast an object's centre 0.5 s ahead from the tracking loop's state, on a conveyor
  seen by four fused stereo cameras.
- **Real test:** 8 held-out takes (25 clean single-object tracks, 1,389 forecasts). The split is
  fixed by name, before any training. The error is measured against the observation that arrives
  0.5 s later; there is no ground truth. Every model's noise scale is tuned on the 16 training takes.
- **Out of session:** one recording from another day with a moved rig (1 track, 22 forecasts). It
  is reported as a transfer check, too small to decide anything.
- **Synthetic scores** for every model:
  - the **standard benchmark**: world v1, all scenes, open loop, 60 Hz, ground truth;
  - a **protocol-matched benchmark**: simulated spheres rolling between rails, observed at 30 fps
    with the real centroid's measured noise and drift, run through the same loop, and scored against
    observations the way the real test is.

## 1. The standard synthetic benchmark does not predict real performance; a matched one does

Across 22 distinct models (7 families, 3 seeds each where available), Spearman's rank correlation
with the real test median:

| synthetic benchmark | rho | 95 % interval (bootstrap over models) |
|---|---|---|
| standard, world v0 | +0.01 | [-0.43, +0.54] |
| standard, world v1 | +0.38 | [-0.10, +0.74] |
| **protocol-matched** | **+0.87** | **[+0.67, +0.94]** |

- **The standard benchmark ranks whole families backwards.** The recurrent models v2 and v2.1 beat
  the window MLPs v1 and v1.1 on it (7.6-9.9 against 11.0-14.5 mm), and are clearly worse on the
  real takes (57-89 against 44-50 mm). The matched benchmark gets them in the right order.
- **The result is robust:**
  - without the constant-velocity baseline and the diverged models: matched +0.88, standard +0.37;
  - simulation-trained models only: matched +0.91, standard +0.32;
  - leaving any one family out: matched +0.80 to +0.90, standard +0.05 to +0.55.

## 2. What makes it predictive: the objects and scenes, more than the sensor

Each ingredient of the matched benchmark was switched on one at a time:

| synthetic benchmark | rho | gain over the standard benchmark (95 %) |
|---|---|---|
| standard (all scenes, open loop, 60 Hz, truth) | +0.38 | - |
| standard, belt regime only (boxes and spheres) | +0.22 | [-0.46, +0.04] |
| standard, spheres only (all regimes) | +0.72 | [+0.05, +0.70] |
| matched scenes (spheres between rails), open loop, 60 Hz, truth | +0.80 | [+0.06, +0.82] |
| + the loop, the 30 fps camera, the drift sensor (full matched) | +0.87 | [+0.17, +0.88] |
| full matched, scored against ground truth | +0.86 | [+0.16, +0.87] |

- **Most of the predictivity comes from evaluating on the deployment's objects and scenes.** The
  real objects are round fruit rolling between rails. Validating on boxes, free flight and belt ends
  (the standard mix) is what misleads.
- **Matching the sensor and protocol adds a little on top** (+0.80 to +0.87).
- **Ground truth is not the issue:** scoring against observations or against truth gives the same
  ranking.
- **Practical rule:** before trusting a synthetic benchmark to choose a model, cut it to the
  deployment's object and scene distribution, and check its rank correlation on a handful of real
  recordings.

## 3. Training on real takes against training on simulation

The architecture is fixed (v3's), and every model's noise scale is tuned on the training takes.
Checkpoints trained with real data are chosen on 5 real validation takes, never the test takes.

| arm | real test p50 / p90 (mm) | out of session p50 (mm) | standard synthetic (mm) |
|---|---|---|---|
| constant velocity | 51.5 / 169 | 29.5 | 19.8 |
| sim only, world v0 (v2.1) | 57-69 / 162-192 | 61-85 | 7.6-7.9 |
| **sim only, world v1 (v3)** | **38-42 / 139-151** | **26-40** | **4.2-4.3** |
| real only (self-supervised, 11 takes, no labels) | 38-44 / **119-128** | 50-71 | 86-96 |
| real only, 5 takes | 36-40 / **112-124** | 52-63 | 73-103 |
| sim, then real (fine-tuned) | 49-50 / 134-135 | 47-65 | 6.2-6.9 |
| sim + real, co-trained from scratch (v4) | 43-55 / 124-138 | 49-122 | 4.7-5.0 |
| v4 with real weight 2.0 (1 seed) | 67 / 157 | 79 | 5.5 |
| sim, matched sensor (1 seed) | 40 / 136 | 45 | 7.0 |
| sim, deployment scenes only (spheres between rails) | TBD | TBD | TBD |
| sim, 4k trajectories (1 seed) | 56 / 147 | 34 | 4.5 |
| sim, 1k trajectories (1 seed) | TBD | TBD | TBD |

**v4 is not promoted.** The rule was set before training: a better real test median than v3, with
the paired bootstrap interval below zero, and a synthetic score at most 5 % worse. v4 fails both:
- median 43-55 against 38-42 mm, significantly worse for two of three seeds;
- synthetic score 10-17 % worse.

What the comparison shows:

- **Unlabelled real data from one session buys the tail, not the median.** Every arm that trains on
  real takes (real only, fine-tuned, co-trained) has a better p90 than v3 (112-138 against
  139-151 mm). Every one has a median no better than v3, and a worse transfer out of session.
  The self-supervised objective rewards learning the session's uncertainty: hand pushes, stalls,
  fruit that stops.
- **More weight on real data, worse median.** Co-training weight 0.5 gives 43-55 mm, weight 2.0
  gives 67 mm.
- **Real-only models learn a session prior, fast, and it does not depend on the amount of data.**
  - With 5 or 11 takes, the chosen checkpoint comes after only 250-750 steps.
  - The same-session median is as good as v3's (36-44 mm), and 5 takes do as well as 11.
  - The simulated physics is absent (73-103 mm on the synthetic benchmark), and out of session
    they are 1.5-2.5 times worse than v3.

  A same-session real test cannot tell a physical model from a session prior; only transfer can.
- **Simulation teaches what transfers.** v3, trained only on world v1, is the best on the median,
  and the best by far out of session (26-40 against 45-122 mm for every real-data arm). The
  simulator's fidelity matters: the same architecture trained on world v0 (no rotation, no rails)
  gets 57-69 mm.
- **The amount of synthetic data matters more than the synthetic benchmark shows.** One seed
  trained on a quarter of the trajectories (4k) scores like v3 on both synthetic benchmarks
  (4.5 and 11.2 mm), but 56 mm on real takes. This is a single seed, so it needs confirming, but
  it points to a blind spot in synthetic validation: data diversity.
- **A realistic sensor model in training is neutral** (1 seed): 40 against 38 mm, the interval
  spanning zero.

## Limits

- One task, one rig, one session for training and testing, and 24 real takes. The out-of-session
  check is a single track.
- There is no real ground truth, so the real score includes the measured centre's drift.
- The matched benchmark's sensor statistics come from this session's training takes (never the
  test takes). It was designed once and never tuned on the correlation, but it suits this rig.
- The model set is what the project produced, not a designed sample of architectures. A second
  simulator and more real data are the next steps (see the paper proposal).
