# LeRealityNet design

## Scope

- **Target:** body dynamics. The network is a process model. At each frame it outputs an
  acceleration plus a per-axis sigma, which is the control input and process noise Q of a Kalman
  filter's predict step.
- **Data:** a built-in simulator (`lrn/sim.py`). Ground truth is exact, and the whole dataset fits in RAM.
- **Compute:** a laptop. One model trains in about two minutes on a CPU.

## The contract

- **Rollout:** every predictor (baselines and network) goes through one integrator,
  p' = p + v dt + a dt^2 / 2, v' = v + a dt, starting from the last observed position and a
  least-squares velocity.
- **Loss:** the Gaussian negative log-likelihood of the true positions over an 8-frame rollout.
- **Uncertainty:** the head's acceleration sigma, held over the rollout, gives a position sigma of
  sigma (h dt)^2 / 2 at horizon h. The same number serves the loss at every horizon and is the
  filter's Q (derivation in `lrn/predict.py`).
- **Inputs:** only what a 3-D map of the scene would show: the position history, the support profile
  under and around the body, and the body's extent.
- **Hidden:** gravity, belt speed, restitution, friction and contact are never inputs. The "g given"
  row is a ceiling and is never a candidate.

## First gate (`docs/results.md`, 23 Sep 2026): what it says

- **Overall, h = 8:** learned 5.4-6.2 mm p50 against cv 13.8 and bal_g 12.3.
  - Most of the win is at rest (1.3-1.5 vs 8.7 mm), where cv integrates the noise of a 4-frame velocity.
  - On the belt: 4.4-5.1 vs 10.1 mm.
- **Free flight is NOT won:** learned 34.5-76.6 mm against bal_g 25.6, with a large spread across
  seeds. Even the g-given ceiling (26.0) only matches bal_g.
  - Suspect (derived, not yet measured): the rollout's initial velocity. The 4-frame least-squares
    slope is the velocity 1.5 frames ago.
  - For a falling body it lags by g * 1.5 dt: 0.33 m/s at g = 13, about 43 mm over 8 frames.
  - bal_g carries the same lag, and a single-step acceleration cannot cancel it cleanly.
- **h = 30 (never trained):** learned diverges in free flight and landing (655-1676 mm p50 against
  cv 403 / 569). It keeps the belt and rest wins.
- **Calibration:** under-confident at h = 8. The 1-sigma coverage is 0.88, against 0.683 for a Gaussian.

## Next, in order (proposed)

1. **Velocity lag.** Have the head output a velocity correction at step 0, or start from a
   quadratic fit. Re-gate against bal_g on the same start.
2. **h = 30 stability.** Train on H = 30, or on a curriculum from 8 to 30. Check that the belt and
   rest rows hold.
3. **Calibration.** Try a per-horizon or learned correlation instead of the fully correlated sum.
4. **Harder cases, one at a time:**
   - tracker-style velocity errors (a biased, lagging velocity instead of a clean one);
   - occlusion gaps in the history;
   - a second body in contact;
   - rotation;
   - a coarse occupancy window of the scene.
5. **Surprise detection.** Flag observations the predicted distribution calls unlikely
   (normalised innovation squared).
