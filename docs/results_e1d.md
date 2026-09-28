# E1d: diversity against labels

Computed by `python -m lrn.e1 e1d-eval` (results/e1d.json). E1's self-trained and oracle arms at
strength 1, trained on 16 installations with 250 observed trajectories each (the same total as E1's
4 x 1,000), tested on E1's 4 new installations (the same test set as E1, so paired) and on held-out
trajectories of their own installations. 0.5 s forecast median error against the truth, mean of 2
seeds (mm); the paired difference is 16 installations minus 4, per track, 95 % bootstrap.

| arm | new systems, 4 installations | new systems, 16 installations | paired difference | own systems, 4 / 16 installations |
|---|---|---|---|---|
| twin (for reference) | 39.1 | - | - | 39.9 / - |
| oracle (truth) | 55.0 | 41.4 | -10.5 [-12.4, -9.0] | 27.2 / 34.0 |
| self-trained (observations) | 53.6 | 46.6 | -2.4 [-3.9, -1.2] | 35.2 / 42.7 |

Per seed (paired, new systems): oracle -11.9 [-14.2, -10.1] and -8.5 [-9.6, -7.2]; self-trained
-7.4 [-8.8, -6.2] and -1.7 [-3.5, +0.3]. The own-system columns use different test sets (4 against
16 installations) and are not paired.

**Prediction** (set before the runs): both arms' new-system error falls by at least a third of its
gap to the twin, with the paired interval below zero. **Holds** for both: the oracle falls 13.6 mm
(needed 5.3), the self-trained arm 7.1 mm (needed 4.8), though one of its seeds does not move
significantly.
