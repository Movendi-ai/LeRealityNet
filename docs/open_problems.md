# Open problems

Each problem below is small enough for a student project and measured by a harness that already
exists. For each one: the number to beat (v2.1, `results/*.json`), the command that measures it, and
where to start. Please open an issue before you start, so that efforts do not collide.

## 1. Free flight: learn the parabola

**Status.** In free flight at 0.5 s, v2.1 is 8.1-9.2 mm off (v2: 9.5-11.6, v1.1: 21-24, v1: 35-40).
It beats a least-squares parabola through the same 32 frames (14.4 mm). The ballistic model given the true g
is 5.1 mm off.

**Measured by:** `python -m lrn.gate`, the "free" column at h = 30.

**Question.** Can a learned model match an analytic one in the regime where the analytic one is
right, without losing the regimes where it is wrong (landing 18.5-19.8 mm, bounce 36.3-37.8 mm)? Can a
learned model reach the ballistic model's 5 mm without being told g?

**Starting points.**
- v2.1's latent already carries gravity (probe R² 0.42 after 90 frames), but not perfectly. A larger
  or better-trained latent, or an explicit per-body gravity estimate inside it, may close the rest.
- Mixture-of-experts gating on contact.

## 2. Calibrated long-horizon uncertainty

**Status.** v2.1's 1-sigma coverage is 0.83-0.84 at 0.133 s and 0.88 at 0.5 s, against the 0.683
of a Gaussian. In the loop, one noise scale is tuned per model (x2-x4 for v2.1).

**Measured by:** `python -m lrn.gate`, the calibration tables.

**Question.** Can the model output a calibrated distribution at every horizon, with no
post-hoc scale? Could it even output the right shape: bimodal at a table edge, heavy-tailed at a
bounce?

**Starting points.**
- A learned correlation between the per-step acceleration errors.
- Mixture density heads.
- Conformal calibration per regime.

## 3. Bounces with hidden restitution

**Status.** At a bounce, h = 30 is 36.3-37.8 mm off. It is 11.9 mm when the network is given g.
Restitution (0.1-0.7) is never given. v2.1's latent decodes restitution only weakly (probe R² 0.25
after 90 frames).

**Measured by:** `python -m lrn.gate`, the "bounce" column; `python -m lrn.identify` splits it by
whether the body's g was identified.

**Question.** How can a model know g for a body it has not seen fly (a prior, or the other bodies in
the scene)? How many bounces must it see before it knows an object's restitution, and can it carry
both as a per-object state across occlusions?

**Tried: a bigger memory.** A 128-float latent in place of 64 (`--latent 128`; 4k-step pilots,
seed 0, 24 Sep 2026) was within noise of the 64-float one. At 0.5 s: bounce 42.8 vs 43.5 mm,
landing 39.4 vs 42.0 mm, free flight 15.1 vs 14.0 mm. Loop identity was the same, and filtering was
0.71 vs 0.61 mm. Memory size is not the bottleneck; training length was (v2 -> v2.1).

**Most "bounces" are falls.** In world v1, 83 % of the "bounce" windows are bodies sliding off the
end of the belt, not rebounds. Their error is gravity (sampled in 1-25 m/s^2), which the frames
before the fall do not show. Given the true g, a twin of v3-actions is 12-13 mm off on them, not 33-35.

**Tried: a longer memory.** Training the loop on whole trajectories (`--loop-seg 138`) in place of
60-frame segments: no change (4k-step pilots). The memory does not keep g from an early flight.

**Tried: identify-and-keep gravity** (`python -m lrn.identify`, 20 Nov 2026). Each body's g is fitted
from its own free flights (median error 0.35 %) and fed to a g-given twin. Falls: 33-35 -> 23-25 mm;
falls where g was identified: 29-32 -> 16-18 mm; free flight 29-38 % better; nothing else worse.
The pre-registered bar (identified falls at most 60 % of the release, every seed) failed on one seed
(60.5 %), so it does not ship ([design.md](design.md), [results](results_identify.md)).

**What is left:** falls with no flight seen before (45 % of them, 40 mm; 8-9 mm given g), and true
rebounds, where restitution is the hidden number.

## 4. Learned association

**Status.**
- Association is greedy on NIS inside a 99 % gate, plus two rules (19 Nov 2026, each pre-registered
  in `docs/design.md`):
  - the impulse hypothesis: a track that had its body last frame and suddenly finds nothing, while
    an observation is left unclaimed, may take it if an unknown push of about 1 m/s explains it;
  - elimination: an observation nobody claims (a stray) belongs to a track that holds nothing; a
    track that holds its body after the stray appeared is crossed off; the last candidate takes the
    stray. As many strays as candidates are paired by distance.
- v3-actions: 99.6 % of decisions correct in ordinary scenes, 0.04-0.09 % swaps. Under unexpected
  pushes, 95.0-95.1 % correct, 0.16-0.23 % swaps (70.5-70.7 % with neither rule, 90.2-90.4 % with the
  impulse hypothesis only).
- What is left:
  - a lost body whose rival candidate stays hidden until the end of the scene: nothing crosses it
    off;
  - weak process models: elimination trusts that a free track is really free. With constant
    velocity it gains 2-3 points of correct, but swaps rise from 12 to 15 % (validation).
- Recovery rules that made things worse, all negative results worth knowing:
  - handing leftover observations to leftover tracks without a gate (`recover` in `lrn/multi.py`);
  - a second chance for tracks missing 2+ frames, inside the 99 % gate with the variance inflated
    by (s x frames missed x dt)^2, s swept over 0.5-8 m/s on validation scenes (v1.1, 23 Sep 2026).
    On ordinary scenes it fell from 93.7 % to 76 % correct at s = 0.5 and to 51 % at s = 8, and it
    did not help under pushes (71.1 % -> 70.6 %);
  - the same widening as a second stage after the impulse hypothesis (v3 and v3-actions, s = 0.5-2,
    19 Nov 2026): 7-17 % swaps, in ordinary and pushed scenes alike.

  A gate that grows with the time hidden catches everything. What works is ruling tracks out, not
  widening them.
- **Not tested on real data yet.** The 24 real takes have two or more objects live at once for about
  37 s in all (three at most), and the frames where a hand pushes objects are filtered out of the
  tracks. A real test needs takes with several objects at once, pushed by hand, and known identities
  (for example objects of distinct colours, or identities labelled by hand).

**Measured by:** `python -m lrn.multi` and `python -m lrn.hypotheses` (H2).

**Question.** Can association be learned, for example with a transformer over tracks and
observations, and can it beat two hand-written rules? The number to beat: 95.0-95.1 % correct under
pushes (`python -m lrn.hypotheses`, H2, "+ elimination" rows), with at most 0.3 % swaps, and 99.6 %
correct in ordinary scenes (`python -m lrn.multi`). It should also hold with weaker process models.

**A trade-off measured** (before the impulse hypothesis): train with the unexpected. With 30 % of
training trajectories pushed once (`--train-kicks 0.3`; 4k-step pilot, seed 0, against the same
pilot without pushes), results move both ways:

| metric | pilot without pushes | pilot with 30 % pushes |
|---|---|---|
| association under pushes | 71.9 % | 77.4 % |
| association in ordinary scenes | 96.5 % | 94.1 % |
| identity after 1 s hidden | 0.96 | 0.88 |
| surprise AUROC | 0.998 | 0.989 |

With 10 % pushed (`--train-kicks 0.1`, same protocol): 74.0 % under pushes, 95.0 % ordinary,
identity 0.91, AUROC 0.994. Same pattern, smaller.

The model learns that pushes happen, and it stops being sure of anything. The impulse hypothesis
does the opposite: the model stays confident about physics, and the filter alone allows for the
impossible, only when a body is visibly lost.

## 5. Actions without hedging

**Status.** `checkpoints/v2-actions/` reads commanded pushes: 92.4-93.0 % of associations correct
under announced pushes. v2.1 with the impulse applied by the filter reaches 83.8-85.0 %, and
without the announcement it gets about 70 % (about 95 % with the impulse hypothesis and elimination, problem 4). It is still surprised by unannounced ones (99.8 % flagged).
But trained on half-pushed data, it is worse on ordinary landings (33 mm at 0.5 s, against 27 mm for
v2 at the same training length and 19 mm for v2.1).

**Measured by:** `python -m lrn.actions` and `python -m lrn.gate`.

**Question.** Can a model account for commanded interventions and stay as sharp as the same model
without actions on ordinary physics (v2 at equal training length, v2.1 at 20k steps)? Starting points: fewer pushed training trajectories, a separate action pathway (the
impulse added to the filter's velocity directly), or curriculum training.

## 6. Surprise that explains itself

**Status.** NIS separates unphysical pushes from landings with AUROC 0.999 (v2.1), with no landing
flagged at the threshold that catches 95 % of pushes. It only says how surprising an observation is.

**Measured by:** `python -m lrn.loop`, the surprise tables.

**Question.** Can the model also say what kind of surprise it is? For example: an external force
(push), a changed property (restitution, friction), or a sensor fault (teleport). Can it adapt
online after a change in physics, instead of flagging every later frame?

## 7. The next world

Benchmark v1 exists: rotation (rolling spheres, boxes spinning about the vertical axis) and guide
rails (`docs/benchmark.md`). Point clouds exist too: a synthetic stereo rig, learned measurement,
attention attribution and track births (`docs/design.md`). Still open, each needing a simulator
extension and a new benchmark version:
- collisions between bodies;
- tumbling (boxes rotating about horizontal axes), and rail contact that changes a rolling sphere's
  spin;
- track death, and re-identification of a born track with a lost one (births exist).

## 8. Sim to real

The first real take (`docs/design.md`, "Real takes") is an irregular plastic ball rolling on a belt and
bouncing between guide rails. With no ground truth, the loop scores itself against observations it
has not yet seen (`lrn/take.py`).

- **Dynamics.** Constant velocity forecasts 0.5 s with a 36 mm median error. v2.1 (boxes, no rails)
  gets 82 mm; a shape- and rail-aware model trained on world v1 (v3), told it sees a sphere between
  rails, gets 44-45 mm, and 27-35 mm against constant velocity's 55 mm when both read ObjectNet's
  centres (`docs/design.md`). What is left: rail contacts that change a rolling ball's
  spin, a ball that is not a sphere, and a cold start (the model has about 10 frames to infer the
  belt speed and rolling resistance).
- **Measurement.** ObjectNet reads the real ball as a sphere (P = 0.84-0.92) with a plausible size,
  but on real points its centre jitters about twice as much as the raw centroid and its sigma is
  about 1.6 times too small. Rails, segmentation noise and non-spherical objects in the synthetic
  training are the obvious next step. The raw centroid is steady frame to frame (0.8 mm) but its error grows
  with the time scale (4 mm over 2 s), slow drift or non-smooth motion that a white-noise
  measurement model cannot represent; the filter compensates with a 10 mm R. A measurement model
  with a slow bias, validated against ground truth, is open.
- **Learning from real takes.** Self-supervised fine-tuning on observations matches supervised
  fine-tuning in simulation (`docs/results_selfsup.md`). On held-out real takes, v3 with its noise
  scale tuned on real data beats constant velocity (0.5 s median 38 against 51 mm,
  `docs/results_real_takes.md`); fine-tuning its weights on 31 real tracks, a separate filter noise
  and a tuned measurement noise all did worse. The number to beat is v3's 38 mm; the missing
  ingredient is more takes, varied in objects, speeds and paths.
- **Since then: other days, a second object, and contacts.** On clean single-object tracks from
  other days, v3 ties constant velocity: 18.4 mm on the balls, 31.6 mm on brown eggs (E4,
  `docs/results_e4_balls.md`, `docs/results_e4_eggs.md`). The error sits in the windows with an
  abrupt change: 29 % of the egg forecasts carry 63 % of v3's squared error, 2 % of the ball forecasts
  a third (`docs/results_contact_split.md`). Rail and support contacts applied explicitly in the
  filter, with their parameters identified on the rig from unlabelled observations, halve that error
  for the balls (99 to 48 mm) but not for the eggs, and cost the eggs 6-11 mm on smooth motion
  (E5b, `docs/results_e5b.md`).
- **Contacts for objects that are not spheres.** The contact layer treats every object as a sphere
  of one radius; an egg's distance to a rail depends on how it is turned. **Question:** can a contact
  model that knows the object's orientation (estimated from its points, or carried by the filter)
  keep E5b's gain on the balls and extend it to the eggs? The number to beat: v3's 56 mm on the eggs'
  abrupt windows without losing its 24 mm elsewhere (`python -m lrn.e5 real TAKES --object eggs`).

Proposals are welcome as issues before code.
