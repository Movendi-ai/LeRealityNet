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
| simulation, then fine-tuned on real | 52-56 / 122-134 | 104-118 |
| simulation, then fine-tuned on real with simulation mixed in | 49-50 / 134-135 | 47-65 |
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

## E1 (27 Sep 2026): twin against self-training, with ground truth

Source: [`docs/results_e1.md`](../../../docs/results_e1.md), [`results/e1.json`](../../../results/e1.json),
`lrn/e1.py`, `lrn/reality.py`. Reality: complexity 3 (belt surges and stalls, friction patches,
out-of-round spheres, an operator's hand) at 4 strengths; 4 training installations with 1,000
observed trajectories each; tests on held-out trajectories of the same installations ("same system")
and on 4 new installations ("new system"). The loop at 30 fps on noisy observations, 0.5 s forecast
error against the truth, median, mean of 2 seeds (mm):

| strength | twin, same | self, same | anchored, same | oracle, same | twin, new | self, new | anchored, new | oracle, new |
|---|---|---|---|---|---|---|---|---|
| 0 | 15.9 | 12.3 | 13.5 | 9.2 | 12.1 | 60.2 | 12.0 | 55.2 |
| 0.5 | 29.5 | 24.7 | 27.0 | 19.6 | 27.4 | 56.4 | 26.7 | 52.5 |
| 1 | 39.9 | 35.2 | 37.3 | 27.2 | 39.1 | 53.6 | 35.3 | 55.0 |
| 1.5 | 47.4 | 41.6 | 43.5 | 32.2 | 47.7 | 65.5 | 42.3 | 54.6 |

Paired against the twin (per-track differences, 95 % bootstrap over tracks): self on the same
system -2.2 [-2.9, -1.6] mm at strength 0, growing to -7.3 [-8.3, -5.7] at 1.5; anchored on a new
system -0.1 [-0.2, +0.0] at 0, growing to -5.1 [-6.1, -4.4] at 1.5.

**The decision rules, as fixed before the runs:**

1. At strength 0 the twin is at least as good as self-training: **fails.** Self-training wins on its
   own system even with no hidden effects.
2. Self-training overtakes the twin as complexity grows (a crossover): **no crossover**, because it
   is ahead from the start; its lead grows from 2.2 to 7.3 mm.
3. The anchored arm is at least as good as the better of twin and self on the same system:
   **fails** at strengths 0-1 (0.9-3.0 mm behind self; tied at 1.5).
4. The anchored arm transfers to a new system at least as well as the twin: **holds**, and better
   with complexity (1.2, 3.6 and 5.1 mm better at strengths 0.5, 1 and 1.5).

**What it means for the thesis:**

- **Learning the system from the system pays at every complexity, not only past a threshold.**
  Even when the twin's physics is complete (strength 0), the twin must identify each installation
  (its gravity, belt speed, friction) online from a second of observations, while a model trained
  on the installation has it built in. The prediction of a crossover was wrong in the direction
  that strengthens the thesis's step 4.
- **The value of learning from the system grows with complexity.** The twin's error triples
  (16 to 47 mm). The headroom that ground truth on the system would give (oracle against twin) grows
  from 6.7 to 15.2 mm. Self-training from observations alone harvests about half of it at low
  complexity and about 40 % at the highest.
- **A system-trained model is a specialist.** Self-training and even the oracle (truth, same data)
  are much worse than the twin on new installations (53-66 mm). With 4 installations to learn from,
  more labels do not buy generality; diversity would.
- **Anchored self-training is the only arm never worse than the twin anywhere.** It improves on the
  twin on its own system (1.4-5.5 mm) and, increasingly with complexity, on systems it never saw
  (up to 5.1 mm): it learned something general about the unmodelled effects. The free specialist is
  better on its own system by 0.5-3 mm.
- **So the ideal model is structured:** anchored to simulated physics for generality, specialized by
  self-training for its own system. E2 and E3 test how to have both.

**The tension with the real rig, and the next axis.** On the real rig, self-training on real data
did not beat the simulation-trained model's median; in E1 it beats the twin on its own system. The
obvious difference is the observation budget: E1 gives self-training 4,000 trajectories (about 3.3
hours of observed motion), the real rig gave 71 tracks (about 4.5 minutes). E1b sweeps the budget
(30 to 1,000 trajectories per installation) to find where self-training starts to pay, and so how
much real observation a deployment needs.

## E1b (27 Sep 2026): how much observation does self-training need?

Source: [`docs/results_e1b.md`](../../../docs/results_e1b.md), [`results/e1b.json`](../../../results/e1b.json).
The self-trained arm of E1 with the observation budget per installation swept (4 installations), at
strengths 0 and 1.5, on E1's same-system test sets. 0.5 s forecast median error against the truth,
mean of 2 seeds (mm); in brackets, self minus the twin, paired over tracks, 95 % bootstrap:

| strength | twin | self, 30 | self, 100 | self, 300 | self, 1,000 |
|---|---|---|---|---|---|
| 0 | 15.9 | 16.9 (+1.6 [+1.2, +2.1]) | 13.9 (-0.3 [-1.0, +0.1]) | 12.4 (-2.2 [-2.7, -1.3]) | 12.3 (-2.2 [-2.9, -1.6]) |
| 1.5 | 47.4 | 48.1 (-3.0 [-4.5, -2.0]) | 41.9 (-6.8 [-8.3, -5.5]) | 41.5 (-7.4 [-9.1, -6.1]) | 41.6 (-7.3 [-8.3, -5.7]) |

**The decision rule, as fixed before the runs (the paper's section 5.3 prediction; both halves):**

1. The twin wins at small budgets and self-training takes over at some budget: **fails.** It holds
   at strength 0 (the twin is better at 30 trajectories per installation, tied at 100, and
   self-training wins from 300). At strength 1.5 self-training already wins at 30 trajectories, the
   smallest budget tested, so the twin never wins there.
2. The crossover budget is smaller at strength 1.5 than at strength 0: **holds** (300 at strength 0,
   30 or fewer at strength 1.5).

**What it means:**

- The budget dependence the explanation needs is there: with no hidden effects, self-training needs
  about 100-300 observed trajectories per installation to match and then beat the twin, which is
  how long it takes to learn an installation the twin identifies online.
- With strong hidden effects, the twin's systematic error is so large that even 30 observed
  trajectories per installation are enough for self-training to win; the crossover lies below the
  budgets we tried by the rule's paired statistic (but see the caveat below). Half 1 failed because of
  that.
- **A caveat on the statistic at strength 1.5, 30 trajectories.** The rule is defined on the paired
  per-track difference, which says self-training is better (-3.0 [-4.5, -2.0] mm). The pooled median
  over all forecasts says it is slightly worse (48.1 against 47.4 mm; the figure shows the pooled
  median). Self-training improves most tracks there but has heavier bad tracks. So "the twin never
  wins at 1.5" holds by the rule's statistic and is borderline by the pooled one; the crossover at
  1.5 sits around 30 trajectories per installation, not clearly below it.
- Self-training saturates quickly: at strength 1.5 the error is flat from 100 to 1,000 trajectories.
- For the real rig (one installation, 71 tracks of a few seconds): that sits at the low end of the
  sweep, where the twin wins or ties unless the unmodelled effects are strong. The real result (no
  gain over the simulation-trained model's median) is consistent with a rig whose unmodelled part
  is modest at the median, which the real data also suggested (self-training helped the tail, not
  the median). This is an indication, not a test.

## E2 (27 Sep 2026): which part of the model should self-train? (E1's reality, strength 1)

Source: [`docs/results_e2.md`](../../../docs/results_e2.md), [`results/e2.json`](../../../results/e2.json),
`lrn/e2.py`. Every arm starts from the twin-trained model and adapts on observations only, early
stopped on held-out observations; the noise scale is tuned on held-out observations for every arm.
0.5 s forecast median error against the truth, mean of 2 seeds (mm); arm minus frozen, paired over
tracks, 95 % bootstrap:

| arm (smallest to largest) | same system | vs frozen | new system | vs frozen |
|---|---|---|---|---|
| frozen | 39.9 | - | 39.1 | - |
| + measurement noise | 38.4 | -1.1 [-1.6, -0.5] | 38.4 | -0.1 [-0.7, +0.5] |
| output bias (6 numbers) | 42.5 | +0.9 [+0.6, +1.4] | 40.6 | +0.5 [+0.1, +0.8] |
| acceleration head | 39.9 | 0 (kept the start) | 39.1 | 0 |
| all weights, L2 anchor | 40.9 | -0.2 [-0.9, +0.3] | 36.6 | -2.9 [-3.5, -2.1] |
| all weights, data anchor | 37.3 | -2.9 [-3.3, -2.5] | 35.3 | -3.6 [-4.0, -3.1] |
| all weights, free (from the twin) | 31.7 | -8.1 [-8.9, -7.3] | 43.7 | +0.7 [-0.1, +1.4] |
| (reference) self-trained from scratch | 35.2 | -6.1 [-6.9, -5.2] | 53.6 | +6.3 [+4.9, +8.0] |

**The decision rule, as fixed before the runs:** the smallest arm that beats the frozen model on the
same system and is not worse on new systems is **the measurement noise** (-1.1 mm, transfer
unchanged). The prediction "small and structured" holds in that literal sense. The prediction "the
free arm is the worst on transfer" holds weakly: free is the worst of the ladder on new systems
(pooled 43.7 mm), but its paired difference from frozen is not significant (+0.7 [-0.1, +1.4]).

**What it means:**

- **The smallest parts barely move.** The output bias got worse on the truth while its held-out
  observations improved (early stopping on observations can pick the wrong state); the acceleration
  head and the strongest L2 anchor (100) never beat the start on held-out observations and stayed at
  it. With observations only, a few numbers are not enough to express what the system adds.
- **Adapting everything, starting from the twin, is the best specialist, and a surprisingly good
  generalist.** Free fine-tuning from the twin gains 8.1 mm on its own system, more than a model
  self-trained from scratch on the same data (6.1 mm), and does not lose significantly on new systems,
  where the from-scratch model loses 6.3 mm. The twin's physics survives unconstrained adaptation:
  simulate the laws, then self-train.
- **Anchoring buys transfer.** Both anchors improve new systems by about 3 mm; the data anchor also
  improves the same system by 2.9 mm, the best balance of the ladder.
- **The ideal model, refined:** start from simulated physics; self-train all of it on the system;
  anchor it (to simulated data) when it must also serve systems it has not seen. What to adapt matters
  less than where adaptation starts and what anchors it.

## E2 on the real recordings (27 Sep 2026)

Source: `results/e2_real_{bias,l2x1,l2x100,plain}.json` (new arms, `python -m lrn.tracklets --finetune
--mode/--anchor-l2`), and the earlier real runs for the other arms (`results/real_takes_obs_noise.json`,
`results/real_takes_cotrain.json`, `results/sim2real.json`). Fixed split: 8 test takes (25 tracks);
the other session is 1 track (an indication only). 0.5 s forecast against the next observation;
p50 per seed; in brackets the paired interval against v3 where it excludes zero or matters.

| arm (smallest to largest) | test p50 (mm) | p90 (mm) | other session p50 (mm) |
|---|---|---|---|
| frozen (v3, noise scale tuned) | 38.2 | 144 | 26 |
| + measurement noise | 41.4 (worse, [+0.9, +6.4]) | - | 22 |
| output bias | 40.2-40.9 (intervals span zero) | 142-145 | 31-38 |
| acceleration head | 38.2 (kept the start), 51.6, 54.7 | 140-144 | 26, 71, 76 |
| all weights, L2 anchor (strength 1, chosen on validation) | 40.8-46.3 (one seed worse) | 133-134 | 79-88 |
| all weights, data anchor (co-trained fine-tune) | 49.4-50.0 (worse) | 134-135 | 47-65 |
| all weights, free (plain fine-tune, re-run) | 52.6-56.4 (worse) | 122-134 | 104-118 |

**The decision rule:** no arm beats the frozen model on the test takes, so the answer on real data
is **none**. (Transfer cannot be tested statistically with one track.)

**What it means:**

- **On one session with 71 short tracks, every adaptation is at best neutral on the median, and the
  more the model adapts, the worse it transfers**: the other session's error goes from 26 mm (frozen)
  to 31-38 (bias), 47-65 (data anchor), 79-88 (L2) and 104-118 mm (free). Only the tail improves with
  larger adaptation (p90 144 down to 122-134).
- **This is the small-budget regime of E1b.** In E1's reality with 1,000 observed trajectories per
  installation, free fine-tuning from the twin gained 8.1 mm; with this little real observation the
  same arm loses 14-18 mm. The contrast between the simulated and the real E2 is the budget story,
  seen from the adaptation side.
- **A methodological flaw in the fine-tuning's early stopping.** It scores held-out observations at a
  fixed noise scale (4), where v3 prefers 8. That handicaps the starting model (56.9 mm on the real
  validation takes) and favours adapted models that learned a larger sigma (44.7-46.4 mm), which then
  do worse on the test takes. Early stopping should tune the noise scale for each candidate, as the
  final evaluation does; the E2 simulated arms used the same fixed-scale validation and should be
  rechecked with it fixed.

## E1c (27 Sep 2026): is the twin-trained model confidently wrong at runtime?

Source: [`results/e1c.json`](../../../results/e1c.json), `python -m lrn.e1 calibration`. The loop's
normalized innovation squared (NIS, the runtime surprise signal) on observed frames after settling;
calibrated, 1 % of it exceeds the 99 % gate (11.345) and its median is 2.37.

**The prediction, as set before computing (each model at the noise scale tuned for it on held-out
observations):** the twin's exceedance rises with strength and exceeds the self-trained and
anchored arms' at strength >= 1. **It fails.** At their tuned noise scales every model is
under-confident (median NIS 0.1-0.2, exceedance 0-1.6 % on the same system), and the twin's
exceedance falls with strength (1.3 % at strength 0, 0 % at 1.5): its tuned noise scale grows with the
unmodelled effects (8 to 64), and the assumed 10 mm measurement noise is larger than the true
(about 4 mm). The system-trained models (self, oracle) are over-confident on new systems (3-9 %).

**A secondary measurement (not part of the rule): the twin trusted as designed,** at its simulation
noise scale (2), seed 0, same system:

| strength | exceedance, 10 mm assumed | exceedance, true 4.1 mm assumed |
|---|---|---|
| 0 | 6.0 % (median 0.27) | 6.8 % (median 1.05) |
| 0.5 | 8.5 % (0.55) | 11.0 % (1.61) |
| 1 | 10.1 % (0.83) | 14.5 % (2.03) |
| 1.5 | 11.6 % (1.04) | 16.4 % (2.33) |

**What it means for claim 4.3:** a twin trusted with its own uncertainty is confidently wrong, and
more so as the unmodelled part grows: 6 to 16 times the calibrated rate. Tuning even one number from
the system's observations (the noise scale) removes the over-confidence, and overshoots into
under-confidence, because it is tuned for forecast accuracy, not calibration. The runtime
consequence of a low-fidelity twin is real, and the smallest self-adaptation already addresses it;
calibrating the surprise signal itself would need its own objective.

## E2 rerun with the selection fixed (27 Sep 2026)

Source: [`docs/results_e2_fixed.md`](../../../docs/results_e2_fixed.md), `results/e2f.json`,
`results/e2f_real_*.json`. Early stopping (and the L2 anchor's strength) now scores each candidate at
its best noise scale on the held-out observations. Same arms, seeds and rule; the data anchor is
E1's arm and was not rerun (as planned).

**The two things set before the rerun:**

- **(a) The rule's winner is unchanged:** the measurement noise in E1's reality (-1.1 [-1.6, -0.5] mm,
  transfer unchanged); none on the real recordings.
- **(b) The free arm's same-system gain survives,** unchanged: -8.1 [-8.9, -7.3] mm (the same
  checkpoints were kept); on new systems +0.7 [-0.1, +1.4].

**What moved:** the output bias now keeps its start (identical to frozen; before, +0.9 mm worse); the L2
anchor's gains shrink (same system -0.5 [-0.8, -0.2], new systems -1.3 [-1.6, -1.0], against -0.2 and
-2.9 before; for one seed the start was kept). On the real recordings the fixed selection barely
changes anything: v3's validation score improves only from 56.9 to 53.2 mm, the adapted models still
score 44-48 mm on the validation takes and remain worse on the test takes (free 52-56 mm, other
session 96-113 mm; L2 41-46, 83-88; bias 40-41, 31-38). **So the flaw was not what misled early stopping
on real data:** with 5 validation takes and 8 test takes from one session, fitting the validation takes
does not carry over to the test takes. E2's conclusions stand; they are no longer provisional.

## E1d (27-28 Sep 2026): does diversity, not labels, give system-trained models their generality?

Source: [`docs/results_e1d.md`](../../../docs/results_e1d.md), [`results/e1d.json`](../../../results/e1d.json).
E1's self-trained and oracle arms at strength 1 on 16 installations (250 observed trajectories each;
the same total as E1's 4 x 1,000), on E1's new-system test set (paired with E1's models):

| arm | new systems, 4 inst. | new systems, 16 inst. | paired 16 - 4 (mm) | own systems, 4 / 16 inst. |
|---|---|---|---|---|
| twin | 39.1 | - | - | 39.9 |
| oracle | 55.0 | 41.4 | -10.5 [-12.4, -9.0] | 27.2 / 34.0 |
| self-trained | 53.6 | 46.6 | -2.4 [-3.9, -1.2] | 35.2 / 42.7 |

**The prediction, as set before the runs** (both arms' new-system error falls by at least a third of
its gap to the twin, paired interval below zero): **holds.** The oracle closes almost all of its gap
to the twin (13.6 of 15.9 mm); the self-trained arm closes half of its gap (7.1 of 14.5 mm), with one
seed gaining 7.4 mm and the other not significantly.

**What it means:** generality comes from the number of systems seen, not from labels: with truth
and 16 installations, the model is nearly as general as the twin, which has seen thousands of
randomized ones. Observation-only self-training gains less from the same diversity, and less
reliably. The price is specialization: the same observation spread over more installations gives a
worse model of each (own-system error 27 to 34 mm for the oracle, 35 to 43 mm self-trained).

## E3 (28 Sep 2026): continual self-training across sessions

Source: [`docs/results_e3.md`](../../../docs/results_e3.md), [`results/e3.json`](../../../results/e3.json),
`lrn/e3.py`. Eight installations of E1's reality (strength 1) in sequence, 300 observed trajectories
each, fine-tuning with the fixed selection; after each session, the arm minus the frozen twin against
the truth (paired over tracks, mean of 2 seeds), on the next unseen session ("forward") and on the
session itself; and the standard synthetic benchmark (the twin: 4.3 mm).

| arm | forward, sessions 1-7 (mm) | same session (mm) | synthetic (mm) |
|---|---|---|---|
| anchored continual | -4.0, -6.3, -1.9, -4.6, -4.3, -5.4, -0.2 | -4 to -9 | 6.7-8.4 (stable) |
| free continual | +2.8, -3.7, -2.9, +0.8, +9.5, -3.2, +15.1 | -15 early, -5 at the end | 23 rising to 48 |
| reset (twin fine-tuned per session) | +2.8, -3.8, -1.9, +0.2, -3.8, -4.3, +7.2 | -7 to -16 | 23-32 (not rising) |

**The decision rule, as fixed before the runs:** no arm meets it. The prediction (the anchored arm
meets all three conditions, the free arm fails the third) **fails**: the anchored arm fails all three,
narrowly for (1) (it beats the twin on the next session at sessions 4, 5 and 6, not at 7) and (2) (its
gain is flat, not growing), and clearly for (3) (its synthetic score is 6.7-8.4 mm against the twin's
4.3; stable, but 60-95 % above, not within 5 %).

**What it means:**

- **Anchored self-training transfers from the first session, but does not compound.** After a single
  installation it is already about 4 mm better than the twin on the next, unseen one, and it stays
  there; seven more installations add nothing measurable. Its physics is stable (no drift over the
  sessions) but worse than the twin's from the first fine-tune on.
- **Continual self-training without an anchor erodes.** The free arm forgets more physics at every
  session (synthetic 23 to 48 mm) and its gain on each new session shrinks (-15 to -5 mm); its forward
  transfer becomes erratic (+15 mm after session 7). Resetting to the twin each time avoids the
  accumulation but gains nothing forward.
- **For the thesis:** a self-training model that serves many systems needs an anchor to the simulated
  physics; with it, it gains on the system it lives in and on systems it has not seen, without drifting.
  What it learns across installations saturates quickly: in this reality, the installations share
  little that the twin does not already know, so there is little to accumulate. Whether sessions
  compound in a reality whose installations share an unmodelled structure (say, a common kind of wear)
  is a question E3 cannot answer.

## E2b (28 Sep 2026): a per-installation starting memory

Source: [`docs/results_e2_fixed.md`](../../../docs/results_e2_fixed.md) (row "memory"), `results/e2f.json`.
The twin's weights frozen; each installation's own starting memory (64 numbers, the recurrent state a
track starts from; zero in the twin) learned from its observations, early stopping at each candidate's
best noise scale.

**The prediction, as set before the run** (beats the frozen model on its own installations and
captures at least half of the free arm's -8.1 mm): **fails.** For both seeds early stopping kept the
start (zero memories), so the arm is the frozen twin: 0.0 mm on both test sets.

**Why:** the training likelihood improves (-7.6 to -7.8) while the held-out forecast error gets worse
(41.6 to 46-48 mm): the memories learn something that helps the first frames of a window's likelihood
and hurts the settled loop's forecasts. And a starting memory has little leverage by construction: the
recurrent memory is rewritten by the observations within the settling frames, before any forecast is
scored. The missing rung, if there is one, is a per-installation input the model reads at every step
(a small context vector), not a starting state; E2b does not test that.

## E2c (28 Sep 2026): a twin that reads the physics, identified per installation

Source: [`docs/results_e2c.md`](../../../docs/results_e2c.md), [`results/e2c.json`](../../../results/e2c.json),
`lrn/e2c.py`. The model: v3's architecture trained on world v1 with the physical parameters as inputs
(gravity, belt speed, friction, restitution, rolling resistance; `train --physics-given`, v3's recipe,
2 seeds; its synthetic validation score is 1.05-1.08 mm against v3's 2.19). In E1's reality at strength
1, on E2's test sets; 0.5 s forecast median error against the truth, mean of 2 seeds; the arm minus v3,
paired over tracks, 95 % bootstrap:

| arm | same system (mm) | vs v3 | new system (mm) | vs v3 |
|---|---|---|---|---|
| v3 (the twin) | 39.9 | - | 39.1 | - |
| physics-given, default parameters | 49.5 | +2.8 [+1.8, +3.9] | 55.3 | +8.0 [+6.7, +9.4] |
| physics-given, identified from observations | 33.6 | -5.0 [-6.2, -4.0] | 34.3 | -4.5 [-5.6, -3.7] |
| physics-given, true parameters | 27.7 | -9.2 [-10.2, -8.0] | 27.2 | -7.9 [-9.0, -7.0] |
| (E2) v3, free fine-tune | 31.7 | -8.1 [-8.9, -7.3] | 43.7 | +0.7 [-0.0, +1.4] |
| (E1) oracle, trained on reality with truth | 27.2 | | 55.0 | |

"Identified": the 5 values per installation learned from its observations only, the weights frozen; on
a new installation, identified on arrival from 100 of its observed trajectories.

**The prediction, as set before the runs** (identified beats v3 on the training installations, by -4.0
mm or better, and beats v3 on new installations): **holds on all three.**

**What it means for the thesis:**

- **The laws from simulation, plus the right handful of numbers, match the oracle.** Given its
  installation's true parameters, a model trained only in simulation is as good as a model trained on
  that reality with ground truth (27.7 against 27.2 mm on the same systems), and stays that good on
  systems it never saw (27.2 mm, where the oracle falls to 55). It beats every self-trained arm on both.
- **Self-identifying those numbers from observations gets about half of the way** (-5.0 of -9.2 mm on
  the same systems, -4.5 of -7.9 on new ones), and is the only self-training of any kind that improves
  both the systems it learned and systems it has not seen. On a new system it needs only its first 100
  observed trajectories.
- **The unmodelled effects remain:** reality's belt surges, patches, out-of-round objects and hands
  are not in the 5 parameters, yet knowing the parameters recovers most of the oracle's accuracy. What
  the twin lacked in E1 was mostly system identification, not missing physics.
- **A physics-given model must identify:** with default parameters it is worse than v3 (+2.8 and +8.0
  mm); it relies on its inputs.
- This is the structured self-training the paper argues for, in its cleanest form: universal laws
  learned in simulation, a few physical parameters per system learned from the system's own
  observations, and a hard boundary between the two (the weights frozen).

## E2c on the real recordings (28 Sep 2026)

Source: [`results/e2c_real.json`](../../../results/e2c_real.json), `python -m lrn.e2c_real`. The benchmark's
protocol (fixed split, 8 test takes, noise scale tuned on the training takes, paired over tracks
against v3); the other session is 1 track.

| model | test p50 (mm) | vs v3, p50 (mm) | other session p50 (mm) |
|---|---|---|---|
| v3 | 38.2 | - | 26.3 |
| physics-given s0, default parameters | 48.8 | [+3.5, +16.2] | 18.3 |
| physics-given s0, identified | 48.8 (early stopping kept the defaults) | [+3.5, +16.2] | 18.3 |
| physics-given s1, default parameters | 50.4 | [+4.1, +18.1] | 19.8 |
| physics-given s1, identified | 54.2 | [+9.2, +18.4] | 45.5 |

**The prediction, as set before the run** (identified beats v3 on the test takes and is not worse on
the other session): **fails.** The physics-given model is worse than v3 on the real test takes with
default parameters (by 10-12 mm), and identification from the real fit takes does not rescue it: for
seed 0 early stopping kept the defaults, for seed 1 the identified values are implausible (gravity 3.5
m/s^2, belt speed 1.0 m/s, friction 0.09) and worse. The noisy real observations (centroids, hand-
pushed fruit, 31 short tracks) do not pin down 5 parameters, and a physics-given model is more sensitive
to wrong parameters than v3, which learned to infer them. The single other-session track favours the
default model (18-20 against 26 mm), which one track cannot support.

**For the thesis:** the controlled result (E2c) does not carry over to this rig as designed. Two
things differ: identifiability (5 free parameters against a few short, noisy, hand-disturbed tracks)
and prior knowledge (a real rig's gravity is known). The second is testable at once; see below.

**Post hoc (not pre-registered): gravity known.** A real rig's gravity is 9.81 m/s^2, so the same run
with gravity fixed there and the other 4 parameters identified (`python -m lrn.e2c_real --fix-g`,
`results/e2c_real_g.json`): with the defaults for the other 4, 47.2 and 48.3 mm on the test takes
(paired against v3 [+3.2, +13.4] and [+3.6, +15.3]; other session 18.5 and 21.3 mm); identification kept
those defaults for both seeds (the validation score never improved). Knowing gravity helps by about
1.5 mm and does not close the 10 mm gap to v3.

**Reading:** on this rig the physics-given model loses to v3 before identification matters. A model that
reads the physics as inputs depends on them being right; v3 learned to infer them online from each
track. With plausible values for belt speed, friction, restitution and rolling resistance, the real
fruit (pushed by hand, measured as noisy centroids) is not the physics the model expects, and 31 short
tracks do not identify better values. The thesis's recipe needs identifiable parameters: enough clean
observation of the system, or measured parameters (a belt speed is easy to measure directly).

**Post hoc (not pre-registered): the belt speed estimated directly from the tracks.** The belt speed
estimated from the training takes (never the test takes) as the median of the tracks' median forward
speed; a robust statistic of what the observations show and a proxy (the fruit rolls and is pushed),
not an instrument reading (0.165 m/s, quartiles 0.12-0.22; the default had
been 0.4 m/s), fixed with gravity at 9.81, the other 3 parameters identified
(`python -m lrn.e2c_real --belt-speed 0.165`, `results/e2c_real_gvb.json`):

| model | test p50 (mm) | vs v3 (mm) | p90 (mm) | other session (mm) |
|---|---|---|---|---|
| v3 | 38.2 | - | 144 | 26.3 |
| physics-given, g and belt speed set, the rest default | 43.1 / 41.8 | [-0.1, +9.3] / [-1.7, +7.9] | 150 / 161 | 17.0 / 17.8 |
| the same, 3 parameters identified | 41.0 / 41.3 | [-3.3, +7.2] / [-2.3, +6.5] | 142 / 126 | 22.5 / 40.9 |

(two seeds each). **Estimating the one parameter the observations show directly closes most of the
gap:** from
10 mm worse than v3 to statistically tied (both intervals span zero). The identified friction comes out
negative (-0.6 and -0.8), which is unphysical: with these observations the fit exploits the input
rather than measuring friction, so the identified rows are not a physical identification. **On this rig,
a parameter estimated directly from what the observations show works, and parameters fitted through
the model do not;** a laws-plus-parameters model needs its parameters measured or estimated directly,
or observations clean enough to identify them within physical bounds.

**Restitution and rolling resistance estimated directly (prediction set before scoring).** From the
training takes only (`scripts/estimate_contact_params.py`): rail restitution 0.22 (quartiles 0.10-0.36,
30 contacts within 15 mm of a plausibly measured rail; many balls nearly stop against the rail);
rolling resistance 0.022 (quartiles 0.012-0.039, 29 relaxations of the speed relative to the belt).
Sliding friction cannot be estimated at 30 fps (a slip resolves within one frame, about 12 ms) and stays
at 0.5. With gravity 9.81, belt speed 0.165, restitution 0.22 and rolling resistance 0.022, nothing fitted
(`results/e2c_real_est.json`): 42.8 and 41.2 mm on the test takes (paired against v3 [-2.6, +11.2] and
[-6.6, +10.2]); other session 18.7 and 24.8 mm. **The prediction (beats v3) fails:** it ties v3, and
adding restitution and rolling resistance changes almost nothing from the belt speed alone (41.8-43.1
mm). On this rig the belt speed is the parameter that matters; the physics-given model, given every
parameter we can estimate from the recordings, ties the model that infers them online.

*Note (28 Sep 2026): the objects on the real rig are irregular plastic balls, not fruit, as earlier
entries in this file said.*

## E4, eggs (28 Sep 2026): another day, and a shape the simulator never makes

Source: [`docs/results_e4_eggs.md`](../../../docs/results_e4_eggs.md), [`results/e4_eggs.json`](../../../results/e4_eggs.json),
`lrn/e4.py`, `scripts/select_takes.py`. The shared store has no labels of what each take shows; a search
by colour and shape found brown, egg-shaped objects. Over the 121 candidate takes they are smaller than
the balls (median 5.2 x 4.1 cm against 8.2 x 6.9 cm, measured the same way; the balls measure the same on
every day, so the scale is consistent) and elongated (principal-axis ratio 1.32, quartiles 1.25-1.40,
against 1.18 for the balls). Two caveats: the 23 Sep objects are larger and more elongated than the
16 Sep ones (6.9 x 4.9 cm, ratio 1.42, against 5.0 x 3.9 cm, 1.27), so they may be eggs of another size or
another object; and **the belt was stopped on 16 Sep** (85 % of that day's tracks have a median forward
speed under 0.05 m/s: the eggs were rolled or pushed by hand and stopped), while it ran at about 0.17 m/s
on 17 and 23 Sep. So the training day differs from the test day in belt motion and in object size.

Split by day: train on 16 Sep (60 takes, 60 tracks, 13,709 observations), validate on 17 Sep (14), test
on 23 Sep (44 tracks, 8,474 observations). 0.5 s forecast against the next observation; paired over
tracks:

| model | p50 (mm) | p90 (mm) | vs v3 (mm) |
|---|---|---|---|
| constant velocity | 32.8 | 104.7 | [-0.7, +3.1] |
| v3 | 31.6 | 92.0 | - |
| physics-given, the day's belt speed estimated (2 seeds) | 29.4 / 29.6 | 85.1 / 86.4 | [-5.2, +1.9] / [-5.8, +2.3] |
| v3, data-anchored fine-tune on 16 Sep (2 seeds) | 29.6 / 28.3 | 83.9 / 73.7 | [-4.2, +0.2] / [-5.7, -0.7] |
| self-trained on 16 Sep only (2 seeds) | 32.8 / 25.5 | 76.4 / 71.3 | [-3.0, +5.1] / [-9.3, -3.0] |

**The predictions, as set before the runs:**

1. v3 beats constant velocity: **fails** (they tie).
2. the self-trained model does not beat v3's median: **fails**; one seed beats it by 3-9 mm, the other
   ties.
3. the data-anchored fine-tune is not worse than v3: **holds** (one seed is significantly better).
4. the physics-given model is not worse than v3: **holds**.

**What it means:** on eggs, every model trained or adapted on real observations improves the tail (p90
71-86 against v3's 92 mm), and one self-trained seed is the first real-data model in this project to
beat the simulation-trained one on the median, trained on a different day, with the belt stopped, and
tested on larger objects on a moving belt. That argues against the paper's real-data claim "unlabelled
real data buys the tail, not the median" as a general rule: with 60 takes of a new object, it can buy
the median too, if unreliably (one of two seeds). v3 does not beat constant velocity on eggs: a shape it
never saw in simulation, told it is a sphere.

## E4, balls (28-29 Sep 2026): the same test on the irregular plastic balls

Source: [`docs/results_e4_balls.md`](../../../docs/results_e4_balls.md), [`results/e4_balls.json`](../../../results/e4_balls.json).
Clean single-object ball takes, split by day: train on 22 Sep (31 takes, 28 tracks, 4,069 observations),
validate on 16 Sep (17 tracks; the belt stopped and no rails detected that day), test on 23 Sep (65
tracks, 9,212 observations). The belt ran at 0.20 m/s on the training day and 0.18 m/s on the test day.

| model | p50 (mm) | p90 (mm) | vs v3 (mm) |
|---|---|---|---|
| constant velocity | 17.6 | 46.7 | [-2.1, +0.4] |
| v3 | 18.4 | 42.2 | - |
| physics-given, the day's belt speed (2 seeds) | 19.4 / 20.0 | 40.0 / 41.9 | [-1.4, +3.2] / [-1.2, +4.5] |
| v3, data-anchored fine-tune (2 seeds) | 17.1 / 19.4 | 39.5 / 45.6 | [-2.2, -0.4] / [-0.0, +2.1] |
| self-trained on 22 Sep only (2 seeds) | 17.1 / 21.0 | 36.4 / 40.4 | [-2.8, +0.3] / [+0.7, +4.3] |

**The predictions:** 1 (v3 beats constant velocity) **fails** (they tie); 2 (self-trained does not beat
v3) **holds** (one seed ties, one is worse); 3 (data-anchored not worse) **holds** (one seed slightly
better); 4 (physics-given not worse) **holds**.

## E4 overall

- **On clean single-object tracks with a steadily running belt, v3 does not beat constant velocity**
  (balls 18.4 against 17.6 mm, eggs 31.6 against 32.8, both ties). The errors are low (17-33 mm against
  38-51 on the hand-pushed 25 Sep session): with nothing disturbing a ball on a steady belt, constant
  velocity is near the best, and learned physics has little to add. v3's advantage on the 25 Sep session
  came from the disturbed motion (hands, stops, rails).
- **Adapting with the simulated physics as an anchor is never worse than v3** (both objects, all four
  seeds; significantly better for one seed of each), and the physics-given model with the day's belt
  speed estimated directly ties v3 on both objects. The paper's structured recipes hold on other days.
- **Self-training on real observations alone is seed-dependent and object-dependent:** on eggs one seed
  beat v3 on the median by 3-9 mm (trained on a day with the belt stopped); on balls one seed was worse by
  1-4 mm. The paper's "real data buys the tail, not the median" holds for the balls and not for one egg
  seed; it is a tendency, not a rule.
- **Every real-data arm improves the tail on both objects** (p90 36-46 against v3's 42 on balls, 71-86
  against 92 on eggs), except one anchored ball seed (45.6).

**Correction of protocol (29 Sep 2026): the test day's belt speed held out.** The physics-given arm had
estimated the test day's belt speed from the same tracks it was scored on. Rerun cleanly
(`python -m lrn.e4 --vb-holdout`, `results/e4_*_vbheld.json`): the belt speed from the first third of the
test day's takes by time (a deployment's first tracks), every arm scored on the remaining two thirds (no
training in this variant). Eggs: belt 0.172 m/s (0.179 before); on 30 tracks, v3 34.8, constant velocity
36.1, physics-given 32.2 / 32.2 mm, paired against v3 [-6.2, +2.2] / [-6.8, +2.9]. Balls: belt 0.190 m/s
(0.182 before); on 38 tracks, v3 19.0, constant velocity 18.1, physics-given 19.6 / 20.3, against v3
[-2.3, +3.2] / [-2.1, +4.6]. **The conclusions are unchanged:** the physics-given model ties v3 on both
objects (prediction 4 holds), and v3 ties constant velocity.

## Contact split of E4's real-take errors (post hoc, 1 Oct; docs/results_contact_split.md)

Prompted by an external reviewer (iMODE track): networks represent contact forces badly because they are
singular; his group moved to separating smooth and singular forces. Splitting E4's test-day forecasts:
- **near-rail windows don't separate the errors:** the objects ride the rails, a smooth sustained contact;
- **windows with an abrupt change (acceleration > 1.5 m/s²) hold the error:** for eggs, 29 % of forecasts
  and 63 % of v3's squared error; for balls, 2 % and 33 %. On smooth motion, every model, constant
  velocity included, ties v3;
- **self-training wins exactly there:** both self-trained seeds beat v3 on the abrupt windows for both
  objects (eggs [-14.3, -6.8] and [-16.5, -9.8] mm; balls [-104, -33] and [-69, -16] mm) and tie or lose
  slightly elsewhere.

For the paper: this supports the thesis's split. The smooth laws come from simulation; the system-specific
impulsive events (this rig's contacts, hands, collisions) are what self-training on the system adds. It is
also related work: hybrid models with explicit impulse handling. Caveats: post hoc, "abrupt" is defined
from the observations, and the ball subset is small (116 forecasts).

## E5 / E5b: a hybrid with explicit contacts (pre-registered; docs/results_e5.md, docs/results_e5b.md)

Following the reviewer's smooth/singular split: the filter applies rail and support contacts explicitly
(restitution and two geometric offsets per installation, identified on the training day by the
observation likelihood, every weight frozen); the network models the rest. E5 (first build) failed on
an implementation gap (no resting threshold, which also made the trained networks fragile at 30 fps);
E5b fixed it and was rerun under the same predictions.

- **Spheres (balls): the split works.** The E5b hybrid halves v3's abrupt-window error (48 / 51 vs 99 /
  105 mm) and ties or beats it elsewhere, matching the self-trained models; even the contact layer on
  the unchanged v3 does nearly as well (50-55 mm). With the anchored fine-tune on top: 41 / 15 mm, the
  best model on balls.
- **Elongated objects (eggs): it does not.** The layer models every body as a sphere; on eggs it helps
  the abrupt windows a little and costs 3-11 mm on smooth motion. Self-training remains best there.
- **The identified contact parameters are physically plausible and stable across seeds:** rail
  restitution 0.2-0.4 for the balls (0.22 from directly observed rail bounces), 0.55-0.75 for the eggs;
  the rail offset 14-16 mm for the balls (their detected centres overshoot the measured rail), about 0
  for the eggs.

For the paper: explicit, simulated contact laws plus a handful of parameters identified on the system
recover what self-training learns, when the contact model fits the objects (spheres). When it does not
(eggs), self-training on the system is the more reliable route: the same argument as the digital twin's,
at the scale of one contact model.

**Post hoc, E5b's one odd row (22 Oct).** v3 + contacts seed 0 was worse on the balls' smooth motion
(28 vs 17.5 mm for seed 1). The cause is the resting threshold acting on a network never trained with
it: switched off, seed 0 returns to 18-21 mm on the training day, seed 1 is unaffected, and the hybrid
trained with the threshold has no such cost. For the paper: bolting a physics layer onto a learned
model can interact with its memory in seed-dependent ways; train with the layer in the loop.

## E6: real cube tosses with ground truth (pre-registered; docs/results_e6.md)

The public ContactNets tosses (570 tosses of a 10.48 cm cube, tracked at 148 Hz; 82 test tosses) give
the first real data with ground truth: frequent impacts, a non-spherical body, orientation observed.

- **The twin beats pure self-training** (prediction 1 fails, both seeds): 15.7 / 17.1 vs 19.3 / 29.5 mm
  at 0.25 s, even though the twin's boxes never tumble.
- **Self-training wins where motion is smooth and short-term**: best at 0.1 s (3.2 / 3.6 mm) and on the
  windows without an impact (11.5 / 14.9 vs 15.7 / 15.8), worst on impacts (28.7 / 48.9 vs 15.7 / 20.1).
  It is also the least stable across seeds.
- **The anchored fine-tune (twin + the system's observations) is the best model** on both seeds:
  12.0 / 13.1 mm, better than the twin by 1.6-6.1 mm (paired intervals below zero).
- **Contacts placed by the observed orientation hurt** (prediction 3 fails): held fixed through a
  forecast of a tumbling cube, the lowest corner is wrong; the flat support with an identified offset
  does better. Identified restitutions 0.10-0.20, near the authors' 0.125.
- The toss twin beats the conveyor release v3 by 10-18 mm: a twin of the right system matters.

For the paper: on a contact-dominated real system with ground truth, the laws (contacts) are what
simulation teaches and self-training alone does not learn them from 406 tosses; the system-particular
part (smooth motion, the rig's offsets) is what the system's own observations teach. Combining the two
is best; either alone is not. This sharpens the thesis to its anchored form.

## E6b: how many real tosses, and what the simulated mix does (pre-registered; docs/results_e6b.md)

- **Never worse than the twin** at any budget (10 to 406 tosses): selection on the validation tosses
  falls back to the twin when fine-tuning does not help.
- **The budget needed varies by seed by an order of magnitude:** seed 0 gets its whole gain from 25
  tosses (15.7 -> 12.2 mm); seed 1 does not leave its twin below 100 tosses and keeps improving to 406
  (17.1 -> 13.1 mm).
- **Real tosses teach the smooth motion, not the impacts:** the fine-tuned models improve the windows
  without an impact (16 -> 8-9 mm) and tie or lose to the twin on the impact windows.
- **The simulated mix is not what keeps the contacts:** without it, seed 0 ties at impacts and is
  better elsewhere; seed 1 never leaves the twin without it.

For the paper: the anchored result of E6 stands, but its budget is not a constant of the system; with
validation-based selection it is safe to start small and keep collecting. The laws (contacts) come
from simulation; what the system's observations add is the smooth, system-particular motion.

## E7: a twin that tumbles (pre-registered; docs/results_e7.md)

- All five predictions fail. Seed 1's twin diverged in training (NaN from step 8,000); its kept early
  checkpoint is 117 mm on the real tosses: uninformative.
- Seed 0: overall a tie with E6's twin (14.2 vs 15.7 mm); **better between impacts** (10.3 vs 15.7)
  and **much worse at impacts** (27.6 vs 15.7). Fine-tuning on the real tosses does not improve it.
- A more faithful twin of the motion (tumbling) is not a more faithful twin of the contacts: corner
  impulses with the authors' identified restitution and friction mispredict the real impacts.
  Acosta, Yang and Posa (RA-L 2022, arXiv 2110.00541) found the same with Drake, MuJoCo and Bullet
  on these tosses: identified parameters capture the inelastic impacts, not the elastic ones. (The
  ContactNets paper itself compares only against an unstructured network.)

- Post hoc, seed 2 diverged as well (2 of 3 seeds): v3's recipe is unstable on tumbling data. Its
  early checkpoint repeats seed 0's split, larger (impacts 46.7 mm, the rest 15.0; anchored: the rest
  8.3, impacts unchanged).

For the paper: twin fidelity is not one dial. Adding a missing mechanism (tumbling) helped where it
was missing and hurt where the added model is wrong (the impulses). This supports the structured
route: simulate the laws that transfer, identify the contact parameters from the system.

