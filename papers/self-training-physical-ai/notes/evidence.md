# Evidence in hand (LeRealityNet, 25-27 Sep 2026)

Source: [`docs/sim2real.md`](../../../docs/sim2real.md),
[`docs/results_sim2real.md`](../../../docs/results_sim2real.md) and
[`results/sim2real.json`](../../../results/sim2real.json) in this repository (41 models). The task: forecast a fruit's centre 0.5 s ahead on a conveyor
seen by four fused stereo cameras, inside a Kalman loop with a learned process model. Real test: 8
held-out recordings of one session (25 tracks, 1,389 forecasts), scored against the next
observation (no ground truth). Another session: 1 recording, 1 track (an indication only).

## For thesis step 1: universal physics is best learned from simulation

| training | same session p50 / p90 (mm) | another session p50 (mm) |
|---|---|---|
| simulation only (v3, 3 seeds) | **38-42** / 139-151 | **26-40** |
| real recordings only, no labels (3 seeds) | 38-44 / 119-128 | 50-71 |
| simulation, then fine-tuned on real | 49-50 / 134-135 | 47-65 |
| simulation and real, co-trained from scratch | 43-55 / 124-138 | 49-122 |

- The simulation-trained model has the best median and by far the best transfer to another day.
- Broad synthetic data beats narrow: training on the deployment's scenes only gives 43-45 mm; a
  quarter of the trajectories 41-56 mm, a sixteenth 46-50 mm.

## For thesis step 3: a lower-fidelity simulator trains a worse model

- The same architecture trained on an older simulator without rotation or guide rails (world v0)
  scores 57-69 mm on the real test, worse than constant velocity with no learning at all
  (51.5 mm). The fidelity gap (no rolling, no rails) is exactly what the real scene has.
- A synthetic benchmark built on the wrong objects misleads model selection: over 25 models never
  trained on real data, the standard benchmark's rank correlation with real performance is +0.48,
  against +0.83 for one cut to the deployment's objects (spheres). Validating on boxes when the
  world has fruit ranks whole architecture families backwards.

## For thesis step 4 (partial): the physical system teaches its own behaviour, fast

- A model trained only on 5 unlabelled real recordings matches the simulation-trained model's
  same-session median (36-40 mm) and beats its tail (p90 112-124 against 139-151 mm). It reaches
  its best within 250-750 training steps, and 11 recordings do no better than 5.
- What it learns is the session: hand pushes, stalls, the belt's habits. It knows almost no
  physics (73-103 mm on the synthetic benchmark) and transfers worse to another day.
- In this rig, the "complex system" part is small (a conveyor, a hand, fruit), and the universal
  part dominates the median. The step-4 claim needs a system where the unmodelled part dominates:
  see `experiments/plan.md`, E1.

## Against a naive reading of thesis step 5

- Naive self-training does not work: every way of adding unlabelled real data (alone, fine-tuning,
  co-training) made the median worse, and more weight on real data made it worse still (67 mm at
  weight 2). The self-supervised objective learns the session's uncertainty and costs the typical
  forecast and transfer.
- What did work with real data: tuning one number (the filter's process-noise scale) on real
  recordings. That is the smallest possible self-adaptation, and it is structured: it touches the
  system-specific part (how noisy this system is) and leaves the physics alone.
- So step 5 has to say *how* a model trains itself: the universal physics held fixed or strongly
  anchored, and a separate, small, system-specific part learned from self-supervision. Experiments
  E2 and E3 test this.
