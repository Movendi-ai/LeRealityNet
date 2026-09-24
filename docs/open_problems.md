# Open problems

Each problem below is small enough for a student project and measured by a harness that already
exists. For each one: the number to beat (v1.1, `results/*.json`), the command that measures it, and
where to start. Please open an issue before you start, so that efforts do not collide.

## 1. Free flight: learn the parabola

**Status.** In free flight at 0.5 s, v1.1 is 21-24 mm off (v1: 35-40). A least-squares parabola
through the same 32 frames is 14.4 mm off, and the ballistic model given the true g is 5.1 mm off.

**Measured by:** `python -m lrn.gate`, the "free" column at h = 30.

**Question.** Can a learned model match an analytic one in the regime where the analytic one is
right, without losing the regimes where it is wrong (landing 33-35 mm, bounce 41-43 mm)?

**Starting points.**
- v1.1 already adds a learned correction to the quadratic fit, which halved the gap. The
  correction should vanish when the fit is right, so a learned gate on the fit residual is the
  natural next step.
- Mixture-of-experts gating on contact.
- Longer memory (a recurrent latent in place of 32 frames).

## 2. Calibrated long-horizon uncertainty

**Status.** 1-sigma coverage is 0.79 at 0.133 s and 0.95 at 0.5 s, against the 0.683 of a
Gaussian. In the loop, one noise scale is tuned per model (x4).

**Measured by:** `python -m lrn.gate`, the calibration tables.

**Question.** Can the model output a calibrated distribution at every horizon, with no
post-hoc scale? Could it even output the right shape: bimodal at a table edge, heavy-tailed at a
bounce?

**Starting points.**
- A learned correlation between the per-step acceleration errors.
- Mixture density heads.
- Conformal calibration per regime.

## 3. Bounces with hidden restitution

**Status.** At a bounce, h = 30 is 41-43 mm off. It is 17 mm when the network is given g.
Restitution (0.1-0.7) is never given.

**Measured by:** `python -m lrn.gate`, the "bounce" column.

**Question.** How many bounces must a model see before it knows an object's restitution, and can
it carry that estimate as a latent per-object state across occlusions?

## 4. Learned association

**Status.**
- v1.1 associates by greedy NIS inside a 99 % gate: 93.6-94.6 % of decisions correct, 0.5-0.8 %
  swaps, 4.9-5.6 % of track-frames lost. Under unexpected pushes it drops to about 71 % correct (H2).
- Two recovery rules made things worse, and both are negative results worth knowing:
  - handing leftover observations to leftover tracks without a gate (see `lrn/multi.py`);
  - a second chance for tracks missing 2+ frames, inside the 99 % gate with the variance inflated
    by (s x frames missed x dt)^2, s swept over 0.5-8 m/s on validation scenes (23 Sep 2026). On
    ordinary scenes it fell from 93.7 % to 76 % correct at s = 0.5 and to 51 % at s = 8, and it
    did not help under pushes (71.1 % -> 70.6 %).

  Most tracks that have missed a few frames belong to bodies that are only hidden. Any rule that
  lets them take unclaimed observations creates swaps. Telling hidden from lost is the real problem.

**Measured by:** `python -m lrn.multi`.

**Question.** Can association be learned, for example with a transformer over tracks and
observations, and can it recover lost tracks without creating swaps?

## 5. Surprise that explains itself

**Status.** NIS separates unphysical pushes from landings with AUROC 0.996, but it only says how
surprising an observation is.

**Measured by:** `python -m lrn.loop`, the surprise tables.

**Question.** Can the model also say what kind of surprise it is? For example: an external force
(push), a changed property (restitution, friction), or a sensor fault (teleport). Can it adapt
online after a change in physics, instead of flagging every later frame?

## 6. The next world (benchmark v1)

Each of these needs a simulator extension and a new benchmark version (see `docs/benchmark.md`,
Versioning):
- rotation (full 6-DoF);
- collisions between bodies;
- track birth and death;
- point-cloud observations, with model points in place of one centroid per body;
- sim-to-real on a real conveyor.

Proposals are welcome as issues before code.
