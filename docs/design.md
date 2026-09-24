# LeRealityNet design

## Scope

- **Target:** body dynamics. The network is a process model. At each frame it outputs an
  acceleration plus a per-axis sigma, which is the control input and process noise Q of a Kalman
  filter's predict step.
- **Data:** a built-in simulator (`lrn/sim.py`). Ground truth is exact, and the whole dataset fits in RAM.
- **Compute:** a laptop. One model trains in under ten minutes on a CPU.

## The contract

- **Rollout:** every predictor (baselines and network) goes through one integrator,
  p' = p + v dt + a dt^2 / 2, v' = v + a dt. The start is the last observation and a 4-frame
  least-squares velocity. A predictor may correct that start with `init_state`.
- **Loss:** the Gaussian negative log-likelihood of the true positions over the whole 30-frame
  (0.5 s) rollout.
- **Uncertainty:** the position sigma at horizon h is sigma_p + sigma_v h dt + sum_k sigma_a,k
  dt^2 (h - k + 1/2), with every term treated as fully correlated. The acceleration sigma is the
  filter's Q (derivation in `lrn/predict.py`).
- **Inputs:** only what a 3-D map of the scene would show: the last 32 observed positions, the
  support profile under and around the body, and the body's extent.
- **Hidden:** gravity (1-25 m/s^2 per trajectory), belt speed, restitution, friction and contact
  are never inputs. The "g given" row is a ceiling and is never a candidate.

## How the model got here (each step measured by `lrn.gate`, 23 Sep 2026)

| step | h = 8 p50, all | h = 30 p50, all | h = 30 p50, free flight |
|---|---|---|---|
| cv (floor) | 11.2 mm | 40.1 mm | 294 mm |
| bal_g (true g, no contact) | 10.7 mm | 37.0 mm | 42 mm |
| v0: 8-frame history, trained on h = 8 | 3.9 mm | 14 mm | 416 mm |
| + start-velocity head, trained on h = 30 | 3.3 mm | 11.0 mm | 85 mm |
| + 16-frame history | 2.8 mm | 7.0 mm | 32 mm |
| + 32-frame history | 2.0 mm | 4.3 mm | 24 mm |
| + start-position head, soft sigma ranges (**v1**, 3 seeds) | **1.2 mm** | **2.9-3.0 mm** | **29-30 mm** |

(The v0 row was measured before the current test windows, which now start at frame 31. The other
rows share one test set; `docs/results.md` has the full tables.)

What each step taught:

1. **Train on the horizon you care about.** Trained on 8 frames, the rollout drifts by 0.5 s
   (36 mm p50 on validation). Trained on 30 frames, the same network holds (11 mm).
2. **Gravity is only as good as the memory.**
   - A quadratic fit to n frames with 1.3 mm noise estimates g to about 0.7 m/s^2 at n = 8. That
     alone costs about 90 mm at 0.5 s (derived), and 85 mm was measured.
   - The fit tightens as n^-2.5, and the measured free-flight h = 30 error fell from 85 to 32 to
     24 mm at 8, 16 and 32 frames.
   - The model infers each trajectory's hidden gravity from its own history. That is the first
     "latent physical state" it holds.
3. **Let the model estimate the start state.** The last observation carries the sensor noise, and
   the least-squares velocity lags by a * 1.5 dt. With learned corrections of both, h = 8 fell
   from 2.0 to 1.2 mm.
4. **Never hard-clamp a zero-initialised log-sigma.** The start-position sigma sat at its clamp
   bound with zero gradient, and coverage read 1.00. A sigmoid range fixed it (regression test in
   `tests/`).

## Known limits of v1

- **Calibration.** 1-sigma coverage is right in the dynamic regimes at h = 8 (0.69-0.71 against
  0.683). It is too wide at rest and on the belt (0.83), and at h = 30 (0.93). The fully correlated
  sum is conservative, and a learned per-horizon correlation is the next step.
- **Bounces** are the hardest regime: h = 30 p50 of 42-45 mm without g, against 16 mm with g
  given. Restitution is hidden, so the model has to widen its sigma, and it does.
- **Scope.** Translation only, one body, no occlusion, clean geometry.

## Next

1. **The reality-model loop.** A Kalman filter driven by the learned process model, fed
   observations with gaps (occlusion), with persistence scored through the gaps. Surprise is
   scored from the normalised innovation.
2. **Several bodies and unlabeled observations**, so identity has to persist through occlusion.
3. **Rotation**, a coarse occupancy window of the scene, and tracker-style velocity errors.
