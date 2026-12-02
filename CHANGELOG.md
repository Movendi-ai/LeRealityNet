# Changelog

## Unreleased

- **E8** (pre-registered in `docs/preregistration.md`; `docs/results_e8.md`): the impacts, with the orientation observed. `lrn/e8.py`: a
  diagnostic (the tumbling simulator from the tracked state, training and validation tosses only), the reference R, and
  the oriented twin and its anchored fine-tune. `toss.tumble` (the tumbling integrator from given states;
  `simulate_tumbling` unchanged, bit for bit), `toss.touch_offset` (where the cube will touch), and
  `LatentNet(orient=True)`: the model reads an observed orientation feature that the filter holds (`Tracker.orient`,
  `correct(o=...)`), through training, fine-tuning and scoring. Models that do not read it are unchanged (E6's twin
  rescored identically). Predictions 1 and 5 hold, 2-4 fail: the orientation improves the twin at impacts on every seed
  (16-21 against 21-30 mm), but after fine-tuning on the tosses the gain is gone (15.3-16.6 mm, a tie with E6's twin);
  R, the simulator from the tracked state, is at 7.4 mm.
- **E7b** (pre-registered in `docs/preregistration.md`; `docs/results_e7b.md`): E7's tumbling twin with a stable recipe (lr 5e-4, a guard
  that skips gradient spikes: `train(guard=...)`), seeds 0-2; `lrn/e7b.py`. Predictions 1, 2, 4 and 5 hold, 3 fails
  (seed 0 ties between impacts). Every seed trains to the end; the tumbling twin is worse at impacts on every seed. Fine-tuned
  on the real tosses, it is the best model on them so far (8.0-10.5 mm at 0.25 s against 12.0-13.1 for E6's anchored; not
  predicted), gaining between impacts, not at them.
- **The conveyor benchmark** (`lrn.conveyor`): the team's NEXUS protocol on our takes of 16-23 Sep
  (balls and eggs, the team's registry for the belt state), and on the team's Sept 2 release
  (`--source release`, reproduces their published test rows). The team's ContactSwitchReal runs
  unchanged as a reference; `RigPhysics` is world v1's sphere physics with four numbers fitted on
  the training day.
- **v4, a twin of the conveyor: not promoted** (pre-registered in `docs/design.md`). On the test day
  (23 Sep balls, ADE at 1 / 3 s): the team's model 2.16 / 7.31 cm, the fitted simulator 2.24 / 6.12, v4
  3.54-4.69 / 7.50-9.18, v4 fine-tuned on real tracks 2.22-2.94 / 6.42-7.20. The fine-tune helps
  every seed; only one seed ties the team's model. Table in `docs/results_conveyor_balls_test.md`.
- **Eggs on the conveyor** (pre-registered): the fitted simulator ties the team's model at 1 s (3.64
  against 4.13 cm, interval [-1.07, +0.02]) and halves its error at 3 s (6.10 against 11.58).
- **v5, an experiment on its own branch** (`experiment/v5-physics-residual`): hand-written sphere
  physics plus a learned residual and a start-state correction, trained on the team's Sept 2 release.
  On its test split (balls, ADE at 1 / 3 s) v5s scores 2.24-2.25 / 5.26-5.44 cm against the team's
  2.50 / 8.11. Kept off `main`: its forces are written by hand, not learned. v4wide (v4 on the
  release's rails) ties the team's model at 1 s and beats it at 3 s.
- **v4wide with a learned start: a negative result** (`lrn.start`, pre-registered in `docs/design.md`).
  A head that corrects the loop's start position and velocity, trained through the 3 s rollout,
  the learned forces frozen. Release test (balls, 1 / 3 s): 2.38-2.46 / 5.51-5.70 cm against
  v4wide anchored's 2.46-2.74 / 5.53-6.19 and the team's 2.50 / 8.11. Every seed moves the right way,
  but the gain is clear on one seed of three; all four predictions fail, and it does not ship.
- **v4wide fine-tuned end to end** (`lrn.start e2e`, pre-registered in `docs/design.md`): every
  weight trained through the 3 s rollout on the benchmark's loss. Release test: predictions 20-22
  fail (one seed never left its start; the others tie the team's model at 1 s), but the two trained seeds
  are the best of any arm at 3 s (4.90, 5.22 cm, v5s 5.26-5.44). Our rig's version (v4_e2e) waits
  for the new takes.
- **`rig_physics_obs`**: the fitted simulator started at the observation, not snapped onto the belt.
- **Falls, not bounces** (open problem 3). In world v1, 83 % of the gate's "bounce" windows are bodies
  falling off the belt end; their error is the unknown gravity.
- **Identify-and-keep gravity: a negative result** (`lrn.identify`, pre-registered in
  `docs/design.md`). g fitted from each body's own free flights (median error 0.35 %) and fed to a
  g-given twin of v3-actions: falls 33-35 -> 23-25 mm, free flight 29-38 % better, nothing worse.
  The bar on identified falls (at most 60 % of the release) failed on seed 1 (60.5 %), so the twin
  does not ship and the loop is unchanged. Table in `docs/results_identify.md`.
- **`--loop-seg`** in `lrn.train`: loop training segments of any length (138 = whole trajectory).
  Longer segments do not teach the memory to keep g (a null result).

## Association rules: package 0.5.0 (20 Nov 2026)

- **Announced pushes with the two rules** (`lrn.actions` scores every row with association alone and
  with both rules; prediction in `docs/design.md`, it holds). v3-actions told about every push:
  93.4-94.2 % -> 97.5-97.7 % correct; v3 with the push applied by the filter: 81.8-82.7 % ->
  96.8-97.0 %. With announced pushes the rules cost more swaps (v3-actions 0.5-0.6 %).

- **The impulse hypothesis** (open problem 4; pre-registered in `docs/design.md`, all three predictions
  hold on every seed). A track that had its body last frame and suddenly finds nothing, while an
  observation is left unclaimed, may take it if an unknown push of about 1 m/s explains it
  (`lrn.multi.track(impulse=...)`, `IMPULSE = 1.0`). Under unexpected pushes (H2): v3-actions 70.5-70.7 %
  -> 90.2-90.4 % correct, v3 70.4-70.7 % -> 89.3-89.4 % (after the fix below). Ordinary scenes
  improve too: 97.2-97.7 % -> 99.1-99.4 %, swaps 0.01-0.06 %. On by default in `lrn.multi`
  (`--impulse 0` turns both rules off), H2 and the viewer; the published tables keep the rows
  without it. Widening hidden tracks the same way fails (7-17 % swaps), a third negative result.

- **Elimination** (open problem 4, bodies pushed while hidden; pre-registered in `docs/design.md`,
  all three predictions hold on every seed). A stray observation belongs to a track that holds
  nothing; tracks that hold their body after the stray appeared are crossed off, and the last
  candidate takes it; as many strays as candidates are paired by distance
  (`lrn.multi.track(eliminate=True)`, `ELIMINATE`). With the impulse hypothesis, under unexpected
  pushes (H2): v3-actions 90.2-90.4 % -> 95.0-95.1 % correct, v3 89.3-89.4 % -> 94.4-94.5 %, swaps
  under 0.25 %; ordinary scenes 99.5-99.6 %. On by default in `lrn.multi`, H2 and the viewer.

- **Fix:** under the impulse hypothesis (and the older `recover` option), two tracks could take the
  same observation: the mask of taken observations was built with `scatter_`, and a track that took
  nothing wrote False over observation 0. Fixed (`multi.taken`, regression test); the impulse
  hypothesis' numbers improved slightly and its predictions still hold.

## Model v3-actions: package 0.4.0 (19 Nov 2026)

- **Open source** (in preparation): governance (GOVERNANCE.md, MAINTAINERS.md, Code of Conduct,
  SECURITY.md, CODEOWNERS), contribution by Developer Certificate of Origin with a check on every pull
  request, issue and pull-request templates; the repository moves to a neutral organisation; the paper
  moves to its own repository, its pre-registrations stay as `docs/preregistration.md`; README sections
  on the community and the data.

- **v3-actions, the new default model** (`checkpoints/v3-actions/`, pre-registered in
  `docs/design.md`; all three predictions hold on every seed). v3's recipe, trained with half the
  trajectories pushed once and every push announced as an input. Announced pushes: 93.4-94.2 % of
  associations correct (v3 with the push applied by the filter: 81.8-82.7 %), 1-2 % flagged.
  Unannounced pushes: 99.8-99.9 % flagged. No hedging: world v1, 0.5 s p50 4.6 mm (v3 4.4), landings
  17.7-18.2 mm (v3 17.4-18.2); identity, surprise, filtering and multi-body level with v3. The
  harnesses and the viewer default to it (`model.RELEASE`); `model.CHECKPOINTS` stays v3, which the
  real-data results use. The published tables add its rows; v3's probe moves to
  `results/probe_v3.json` and `docs/results_probe_v3.md`.

- **The probe, H1/H2 and actions studies rerun on v3** (3 seeds, world v0; v2.1's numbers
  reproduce exactly). v3 keeps more of the hidden gravity in its state (probe R² 0.41-0.51 at 150
  frames, against 0.33-0.35 for v2.1), and is level with v2.1 on H1 and H2. It does not fix the
  drop to about 70 % correct association under unexpected pushes. With an announced push applied by
  the filter it is less surprised (8-13 % flagged against 20-26 %) but keeps identity slightly less
  often (82-83 % against 84-85 %). No v3 reads actions yet. v2.1's probe moves to
  `results/probe_v2.1.json` and `docs/results_probe_v2.1.md`. The README's results are now v3's.

- **E6b and E7** (pre-registered in `docs/preregistration.md`; `docs/results_e6b.md`,
  `docs/results_e7.md`): `lrn/e6b.py`, the anchored fine-tune on 10 to 406 real tosses and without its
  simulated mix; `lrn/e7.py`, a twin that tumbles (`toss.simulate_tumbling`: a rigid cube with contacts
  at its corners by accumulated sequential impulses). `python -m lrn.e6 twins` rebuilds E6's twins
  (`--tag` to check a rebuild): seed 0 rebuilt bit for bit. E6b: fine-tuning on 10-406 tosses never
  makes the twin worse, but the budget needed varies by seed by an order of magnitude, and the gain is
  between impacts, not at them. E7: the tumbling twin ties E6's twin overall, better between impacts and
  worse at them; one of its two seeds diverged in training.

- **E6** (`lrn/toss.py`, `lrn/e6.py`, pre-registered in `docs/preregistration.md`;
  `docs/results_e6.md`): the public ContactNets cube tosses (570 real tosses tracked at 148 Hz, with
  orientation; not distributed here) as the first real data with ground truth. A designer's twin of
  their rig beats pure self-training at 0.25 s (15.7 / 17.1 vs 19.3 / 29.5 mm); self-training is best at
  0.1 s and away from impacts; the anchored fine-tune is best on both seeds (12.0 / 13.1 mm). E5b's
  contact layer at the cube's lowest point given its observed orientation (`Tracker(r_support=...)`)
  does worse than a flat support. `python -m lrn.e6 view` writes a Rerun recording of four test tosses
  with every model's forecasts.

- **Licence: Apache-2.0** (with NOTICE), replacing MIT.
- **Code health:** lint clean for CI (`ruff check lrn tests examples scripts`), CI on Python 3.12 and
  3.13; dependencies bounded by the oldest versions tested (torch 2.2, numpy 1.26), ruff pinned;
  checkpoints load with `weights_only=True`; scripts take the takes directory as an argument; dead code
  removed. A clean clone installs and passes the suite on Python 3.12 and 3.13.
- **Tests (44 to 61):** E5's contact layer (rail reflection, a resting ball rests, gradients to the
  identified parameters, the identified table round-trips), E5's window labels and their alignment
  with the scored forecasts, E4's verdicts and belt speed, the take selection, the bootstrap, the
  examples, bit-for-bit reproducible training, the version in sync, no local paths in published files,
  every doc link and quoted path resolves, and **all 31 generated tables in `docs/` (of 33; the other two are written analyses) rebuilt
  from `results/*.json` must match exactly**; the reports' figures are optional so this runs without
  matplotlib.
- **The release rebuilds bit for bit:** `v3_s0` retrained from its seed with today's code has
  identical weights and validation curve to the shipped checkpoint (`checkpoints/README.md`).
- **Harnesses:** each builds its table with `results_md(rep)` from the JSON alone; `paired_bootstrap`
  4-5x faster with bit-identical results; `python -m lrn` lists every harness; `results_attend.md`
  regenerated (rows identical, header updated); E5's raw results in `results/`.
- **Docs:** an index (`docs/README.md`), the shipped models (`checkpoints/README.md`), README file
  tables cover every module, Limits and open problems updated with the real-take results (E4, the
  contact split, E5b).
- **E5 / E5b** (`lrn/e5.py`, `docs/results_e5.md`, `docs/results_e5b.md`, `scripts/contact_error_split.py`,
  `docs/results_contact_split.md`): the real-take error sits in windows with an abrupt change; a hybrid
  process model that applies rail and support contacts explicitly in the filter (restitution and
  offsets identified per installation from unlabelled observations, `train --contacts --contact-rest`)
  halves that error for the balls but not for the elongated eggs.

- **E4** (`lrn/e4.py`, `docs/results_e4_eggs.md`, `docs/results_e4_balls.md`, `scripts/select_takes.py`):
  real data from other days, split by day, and a new object found on the store by colour and shape
  (brown, egg-shaped). On clean single-object tracks v3 ties constant velocity for both objects; the
  data-anchored fine-tune and the physics-given model are never worse than v3; self-training on real
  observations is seed-dependent (one egg seed beats v3 on the median, one ball seed is worse).
- **Rig measurement protocol** (`docs/rig_measurement_protocol.md`, `docs/rig_templates/`,
  `scripts/rig_params.py`): drop and tilt tests for the rig's belt speed, restitution (belt and rail),
  rolling resistance and sliding friction (a held ball on a tilted belt), with templates to fill in and
  a script that turns them into the physics-given model's parameters.
- **Correction:** the objects on the real rig are irregular plastic balls, not fruit, as the docs, the
  README, the summary page and earlier changelog entries said; corrected throughout. **E2c on the real
  recordings with directly estimated parameters** (`scripts/estimate_contact_params.py`,
  `lrn/e2c_real.py --set --no-identify`): restitution 0.22 and rolling resistance 0.022 from the training
  takes (sliding friction is not estimable at 30 fps); with them and the belt speed, the physics-given
  model ties v3 (41-43 against 38 mm), no better than with the belt speed alone.
- **E2c** (`train --physics-given`, `lrn/e2c.py`, `docs/results_e2c.md`): v3's architecture trained with
  the physical parameters as inputs. In E1's reality, with each installation's true parameters it
  matches the oracle trained on that reality (27.7 against 27.2 mm) and keeps it on new installations
  (27.2 mm); with the parameters identified from observations (5 numbers per installation, weights
  frozen) it beats v3 by 5.0 mm on the training installations and 4.5 mm on new ones. The prediction
  held. **E2b**: a per-installation starting memory does not help.
- **E3** (`lrn/e3.py`, `docs/results_e3.md`): continual self-training over 8 installations. Anchored to
  simulation, it is about 4 mm better than the twin on each next, unseen installation from the first
  session on, but the gain does not compound; without an anchor it forgets the simulated physics
  progressively (synthetic 23 to 48 mm). **E1d** (`e1 e1d-eval`, `docs/results_e1d.md`): with 16
  installations instead of 4 (the same total observation), the oracle's new-system error falls from 55
  to 41 mm and the self-trained arm's from 54 to 47: diversity, not labels, gives generality.
- **E2 rerun with the selection fixed** (`e2 --fixed`, `tracklets --select-tuned`,
  `docs/results_e2_fixed.md`): the rule's winner and the free arm's gain are unchanged; E2's results
  are no longer provisional. **E1c** (`e1 calibration`, `results/e1c.json`): at their tuned noise
  scales all models are under-confident; the twin trusted at its simulation scale is over-confident,
  6 to 16 % over the 99 % gate as the unmodelled effects grow.
- **Experiment E2** (`lrn/e2.py`, `docs/results_e2.md`; `fine_tune(mode=..., anchor_l2=...)`,
  `tracklets --mode --anchor-l2`): which part of a twin-trained model should self-train. In E1's
  reality, free fine-tuning from the twin gains 8.1 mm on its own system without a significant
  transfer loss; on the real recordings no adaptation beats v3 and transfer worsens with the size of
  the adapted part. **Correction:** the "fine-tuned" real-data rows of 26-27 Sep described the
  co-trained fine-tune (its checkpoints had overwritten the plain fine-tune's); relabelled, and the
  plain fine-tune re-run (52-56 mm, 104-118 out of session).
- **Experiment E1b** (`lrn/e1.py e1b-*`, `docs/results_e1b.md`): the observation budget
  self-training needs. With no hidden effects, the twin wins at 30 observed trajectories per
  installation, ties at 100 and loses from 300; with strong hidden effects, self-training wins
  already at 30. The pre-registered rule's first half fails (the twin never wins at strength 1.5),
  the second holds (the crossover budget falls with complexity).
- **Experiment E1** (`lrn/reality.py`, `lrn/e1.py`, `docs/results_e1.md`): a richer simulator plays
  reality (belt surges and stalls, friction patches, out-of-round spheres, an operator's hand, at a
  chosen strength) and world v1 plays the digital twin. On its own system, a model self-trained on
  observations beats the twin-trained v3 at every strength (2.2 to 7.3 mm), but is far worse on new
  installations; self-training anchored to simulation is never worse than the twin and increasingly
  better on new installations (up to 5.1 mm). Pre-registrations: `docs/preregistration.md`.
- **Synthetic validation against real performance** (`lrn/sim2real.py`, `docs/sim2real.md`,
  `docs/results_sim2real.md`). Every model is scored on the standard
  synthetic benchmark, on a protocol-matched synthetic benchmark and on the real test takes. Over 24
  models never trained on real data, the rank correlation with real is +0.48 for the standard
  benchmark and +0.83 for the matched one; the deployment's objects carry most of it (ablation).
  Training on real takes (`train --real`, `--sim-weight`, `--real-takes`) buys the tail, not the
  median, and transfers worse out of session. **v4** (simulation and real takes, co-trained from
  scratch) is not promoted: median 43-55 against 38-42 mm for v3. New training options:
  `--sensor matched` (the real rig's noise, drift and rate) and `--scenes spheres-rails` (the
  deployment's scenes only); neither beats v3.
- **`python -m lrn.tracklets TAKE --save run.rrd`: every object of a take in Rerun**, with v3
  predicting on every frame. A view linking (`tracklets.VIEW`) keeps an object tracked where it is
  not a clean single cluster (merged, occluded, missed for up to 1.5 s): the track coasts
  unobserved (its belief drawn faint), the association gate is capped at 15 cm, travel is measured
  along the path, and a track ends when its prediction leaves the belt box. The test set keeps the
  strict linking (`tracklets.BENCHMARK`, unchanged).
- **`lrn/tracklets.py`: real takes as a held-out test set.** It builds per-object tracks from takes
  with several objects, leaving out hands (they are labelled "object" too) and merged pairs. It
  splits the takes before any training and tunes each model's noise scale on the training takes.
  On 24 takes of 25 Sep 2026, v3 forecasts 0.5 s ahead with a 38 mm median error and a 144 mm 90th
  percentile, against 51 and 169 mm for constant velocity (`docs/results_real_takes.md`).
  Self-supervised fine-tuning with early stopping (`selfsup.fine_tune(validate=...)`) did not
  improve the median with 31 training tracks. An earlier, unfiltered run had suggested it cut the
  tail; that came from the hand tracks. Co-training with simulated sequences (`--cotrain`) makes fine-tuning stable across
  seeds but not better. Fine-tuning nearly doubles the model's own sigma, a correct lesson on
  hand-pushed fruit; it is not why the median suffers: with a fixed filter noise
  (`--filter-noise fixed|both`, `Tracker(model_noise=False)`) the fine-tuned models still lose to
  v3, and v3 itself gets worse (46.5 against 38.2 mm; `docs/results_real_takes_filter_noise.md`).
  The model's per-state sigma stays the filter's process noise. Tuning the measurement std too (`--tune-obs`)
  overfits the 16 training takes (v3 41.4 against 38.2 mm on test); the centroid's frame-to-frame
  noise is 0.8 mm (`tracklets.centroid_noise`), and its error grows with the time scale (slow drift
  or non-smooth motion), which a white-noise R cannot model. 10 mm stays. Out of session (the 23 Sep take), v3 with a
  noise scale tuned on real takes beats constant velocity (26 against 29 mm); the fine-tuned models
  transfer worse. New options: `--extra` (out-of-session takes), `--load` (score checkpoints),
  `--object-net` (ObjectNet centres) and `--motion-only` (only the acceleration output is trained,
  which does not help either). On 31 clean tracks, the adaptation that works is tuning v3's noise
  scale on the real training takes.

## Model v3: package 0.3.1 (25 Sep 2026)

Package 0.3.0 (tagged a few hours earlier the same night) had the guide-rail bug described below;
0.3.1 has the corrected world v1, the retrained v3 checkpoints and the regenerated tables.

- **Model v3** (`checkpoints/v3/`, the new default): v2.1's architecture, trained on world v1, and
  reading its geometry (shape, guide rails). World v0: 0.5 s forecast 2.04-2.06 mm, the same as
  v2.1 (the pre-registered check allowed 5 % worse). World v1: 4.4-4.5 mm against 7.7-8.0 mm
  (spheres 7.0-7.3 against 22.7-24.6 mm); identity after a 1 s occlusion 0.95 against 0.88;
  filtered error 0.60-0.61 against 0.88 mm. On the first real take (a fruit rolling between rails)
  the 0.5 s error drops from 82 to 44-45 mm (constant velocity: 36 mm; p90 77-84 against 79 mm).
  Takes measure their belt's channel from the rails' inner faces. `v3_shape_blind_s0` is the
  ablation.
- **Fix, found by review:** the first guide rails put bodies that had gone over them back inside
  the channel (7 % of railed trajectories). v3 was retrained on the corrected world and every v1
  table regenerated. Takes without rails no longer give the model phantom rails, and
  self-supervised windows always end on an observed frame.

- **`lrn/cloud.py`:** synthetic stereo point clouds (two depth cameras, visible faces only, noise
  growing with distance squared, exact occlusion), a classical frontend (support removal, voxel
  clustering, per-object centroid and extent), statistics and a Rerun recording
  (`python -m lrn.cloud`).
- **`lrn/pointenc.py`:** PointObsNet, a learned measurement model (points -> position, per-axis
  sigma, extent). Position error 1.5 mm vs 17.6 mm for the centroid; tracked with v2.1, the filtered
  error is 0.5 mm. Axis-aligned boxes only.
- **`lrn/attend.py`:** AttendNet: foreground points attributed to tracks by attention over the
  tracks' predictions (plus a "nobody" slot), and tentative track births from unclaimed points. On
  pushed multi-body scenes it is 97.4 % correct (92.7 % after the push), against 92.0 % (77.4 %)
  for clusters with a gate tuned on validation and 59.1 % (3.4 %) with the 99 % gate.
  `Tracker.reset` starts a track in place. Checkpoints for the point-cloud models are in
  `checkpoints/cloud/`.
- **`lrn/take.py`: real recordings.** A reader and writer for `movendi-cloudtake-1`, the format
  partners receive and contribute (`docs/data_format.md`). It tracks with delivered labels or
  without them (static-voxel background), at the take's frame rate, and scores the loop without
  ground truth: innovation, forecasts against later observations, and a 0.5 s hide.
  `export_sim` writes simulated scenes in the same format. On the first take, v2.1 loses to
  constant velocity (0.5 s: 89 vs 36 mm): the real object (later identified as a round fruit)
  moves in ways the v0 simulator never produces (see world v1 below).
- **World v1 (benchmark v1): rotation and guide rails** (`sim.simulate(world="v1")`, `--world v1`
  in `lrn.train`, `lrn.gate`, `lrn.loop` and `lrn.attend`). Half the bodies are spheres that roll
  (contact friction spins them up; rolling resistance is hidden), boxes spin about the vertical
  axis, and half the belts run between guide rails. The first real take motivated all three: a
  round fruit rolling and bouncing between the rails. Four scene columns (`shape`, `crr`, `rail_w`,
  `rail_h`) are 0 in world v0, whose sets are bit-identical.
- **Rendering** of turned boxes, spheres and rails (`lrn/cloud.py`); **ObjectNet**
  (`lrn/objects.py`): the measurement model with a kind head (sphere or box, 97.6 %) and a heading
  head (2 degrees), optionally trained on a recorded take's own camera rig.
- **LatentNet `world_v1`:** the model reads v1's geometry (shape, rails); `--shape-blind` is the
  ablation.
- **`lrn/selfsup.py`:** self-supervised training on observations only. On slippery scenes it matches
  supervised fine-tuning: 7.4-7.5 mm against 7.1-7.6 mm at 0.5 s, from 15.5 mm, over two seeds
  (`docs/results_selfsup.md`, `docs/results_selfsup_s1.md`).
- **`lrn/states.py`:** motion states (static, carried, moving on the support, airborne) decoded
  from the model's memory, with balanced accuracy 0.96 against 0.70 from the filter's state
  (`docs/results_states.md`).
- **Takes:** centred on their belt, with rails at its edges; ObjectNet as a measurement model;
  `--shape auto` from its kind head.
- **Training-only options** (the benchmark sets are unchanged): `train --mu-min` (slippery belts;
  it takes the real take's along-belt forecast error from 73 to 28 mm) and `--init` (fine-tune from
  a checkpoint). A skewed-belt option was tried and removed: it helped nothing.

Benchmark versions (the world, splits, seeds and metrics) and model versions are separate. Every
model below is scored on benchmark v0 (`docs/benchmark.md`).

## Model v2.1: package 0.2.1 (04 Sep 2026)

- The v2 model trained for 20k steps instead of 10k. At 0.5 s, landings improve from 27 to 19 mm
  and free flight from 11 to 9 mm. The other benchmarks are essentially unchanged: identity,
  surprise and multi-body; filtering is 0.54-0.64 mm against 0.56-0.57.
- **`--latent N` option.** A 128-float latent was tried and was no better (open problem 3). Checkpoints are in
  `checkpoints/v2.1/`, which is now the default, and training defaults to 20k steps.

## Model v2: package 0.2.0 (24 Aug 2026)

- **LatentNet** (`lrn/latent.py`): a 64-float recurrent memory per body, updated inside the Kalman
  loop from the normalised innovation and the local geometry. There is no history window. It beats
  v1.1 on every benchmark on 3-seed means (identity at the 0.1 s gap is a tie). Checkpoints are in
  `checkpoints/v2/`.
- **v2-actions**: an optional variant that reads commanded pushes (`checkpoints/v2-actions/`,
  `lrn/actions.py`). Models that do not read actions get announced impulses applied by the filter.
- **`examples/tour.py`:** a guided, printed walkthrough of the loop on one body.
- **Harnesses:**
  - `lrn/hypotheses.py`: the position paper's H1 (persistence) and H2 (predictive attribution);
  - `lrn/probe.py`: linear probes of the model state for the hidden physics;
  - `lrn/actions.py`: commanded vs unexpected interventions.
- **Gate:** proper scoring (Gaussian NLL), bootstrap intervals resampled by trajectory, and
  per-body inference cost.
- **Negative results, documented:**
  - lost-track revision;
  - training with unannounced pushes (10 % and 30 %);
  - the learned action variant as a default.

## Model v1.1 (18 Jul 2026)

- DynamicsNet with a learned correction on top of a least-squares parabola through the last 32
  frames (free flight at 0.5 s: 38 -> 22 mm). Checkpoints are in `checkpoints/v1.1/`.
- **Fair baselines:** constant velocity and ballistic now start from a fitted line, and the
  quadratic fit uses 32 frames, all chosen on validation (`lrn/baselines.py`).
- **Outputs:** harnesses write to `out/results/` unless `--publish`, and default to the shipped
  checkpoints.

## Model v1 (12 Apr 2026)

- DynamicsNet: a 32-frame window MLP trained through the differentiable Kalman loop (in-loop loss)
  and an open-loop 0.5 s rollout. Checkpoints are in `checkpoints/v1/`.
- **The loop and its benchmarks:** persistence and identity through occlusion, surprise, filtering,
  and multi-body identity with unlabeled observations.
- **Simulator fix:** the belt-end wall teleported landing bodies (61 % of trajectories).
