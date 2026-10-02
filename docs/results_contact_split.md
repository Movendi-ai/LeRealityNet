# Where the real-take errors are: contacts and abrupt events

*Post-hoc analysis, not pre-registered. Prompted by a reviewer's point that a network represents contact
forces badly, because they are singular (zero except at contact). `python scripts/contact_error_split.py`
reuses E4's saved test-day errors (23 Sep, 0.5 s forecasts); no new runs.*

Each forecast window is labelled from the observed track:
- **contact:** within 10 mm of a rail, a lateral reversal near one, or the centre more than 10 mm above
  resting height;
- **abrupt:** smoothed acceleration above 1.5 m/s² anywhere in the window.

## The geometric contact label does not separate the errors

85 % of egg windows and 63 % of ball windows are near a rail. The objects ride along the rails, so
"near a rail" is mostly sustained contact, which is smooth, and the errors in those windows are close to
the rest.

## The abrupt windows do

| | eggs | balls |
|---|---|---|
| share of forecasts | 29 % | 2 % |
| share of v3's squared error | 63 % | 33 % |
| v3 p50, abrupt vs not (mm) | 56.3 vs 26-31 | 98.7 vs 18-19 |

Paired p50 differences against v3 (bootstrap 95 % intervals over tracks, mm; negative: better than v3):

| model | eggs, abrupt | eggs, not abrupt | balls, abrupt | balls, not abrupt |
|---|---|---|---|---|
| constant velocity | [+1.2, +8.6] | [-1.8, +1.8] | [+26.9, +69.0] | [-2.1, +0.3] |
| physics-given s0 | [-8.1, -1.7] | [-4.4, +5.9] | [-2.5, +32.7] | [-1.3, +3.2] |
| physics-given s1 | [-8.9, -1.2] | [-5.2, +6.2] | [-1.2, +31.8] | [-1.2, +4.5] |
| data-anchored s0 | [-8.9, -1.8] | [-2.5, +1.6] | [-20.1, +6.2] | [-2.2, -0.4] |
| data-anchored s1 | [-10.2, -4.4] | [-3.0, +1.7] | [-12.6, +20.3] | [-0.1, +2.0] |
| self-trained s0 | [-14.3, -6.8] | [-0.1, +8.3] | [-104.4, -32.9] | [-2.7, +0.4] |
| self-trained s1 | [-16.5, -9.8] | [-6.2, -0.2] | [-68.6, -15.8] | [+0.8, +4.4] |

## Reading

- **The error is in the abrupt events.** On smooth motion, every model, constant velocity included,
  ties v3 within a few mm. All the separation is in the windows with an impulsive change. This agrees
  with the reviewer: the hard part is the singular force, not the smooth dynamics.
- **v3 beats constant velocity only there.** It does not on smooth motion.
- **Self-training on the system wins exactly there.** Both self-trained seeds beat v3 on the abrupt
  windows, for both objects, and tie it (or are slightly worse) elsewhere. The model trained on the
  system's own data learns its impulsive events better than the model trained in simulation.

## Caveats

- **Post hoc.** The thresholds were chosen before looking at the errors, but the analysis itself was not
  pre-registered.
- **"Abrupt" comes from the observations.** It also catches what is not a physical contact: a hand, two
  objects meeting, a centroid jump from the segmentation. A window where the observed track accelerates
  is harder for any predictor by construction; the comparison between models is the result, not the
  absolute errors.
- **Small for the balls:** 116 forecasts in a few tracks, hence the wide intervals.
