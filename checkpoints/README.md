# Shipped checkpoints

Every model here was trained on a laptop CPU, in simulation only, except `v5/`. Each process model's `.json` next
to it holds its settings, training time and validation curve. The harnesses use `v3-actions/` when you
have no models of your own in `out/models/`.

| folder | model | world | training | parameters |
|---|---|---|---|---|
| `v5/` | **the conveyor model**, v5s (`lrn/residual.py`): the fitted sphere physics with a residual acceleration and a start-state correction; for the conveyor benchmark (`python -m lrn.conveyor`), not the Kalman loop | real tracks: the team's Sept 2 release, training split, balls and eggs (not shipped) | 60 epochs at most, 3 seeds (under an hour each) | 262 k |
| `v3-actions/` | **the current release**: v3, also reading the actions it is told about (a commanded push) | v1 | 20k steps on half-pushed trajectories, every push announced, 3 seeds (about 2.2 h each, three in parallel) | 46.4 k |
| `v3/` | the previous release, used for the real-data results: LatentNet (a 64-number recurrent memory per body) told each body's shape and the guide rails | v1 | 20k steps, 3 seeds (about 3.4 h each); `v3_shape_blind_s0` is the ablation not told the shape | 45.4 k |
| `v2.1/` | the previous release: LatentNet | v0 | 20k steps, 3 seeds; `learned_g_s0` is the ceiling, told the gravity | 43.8 k |
| `v2/` | LatentNet | v0 | 10k steps, 3 seeds, and the gravity-given ceiling | 43.8 k |
| `v2-actions/` | LatentNet that reads commanded pushes | v0 | 10k steps on half-pushed trajectories, 3 seeds | 44.8 k |
| `v1.1/` | DynamicsNet: a window MLP with a residual on a parabola through the last 32 frames | v0 | 10k steps, 3 seeds, and the gravity-given ceiling | 35.5 k |
| `v1/` | DynamicsNet without the residual | v0 | 10k steps, 3 seeds, and the gravity-given ceiling | 32.4 k |
| `cloud/` | point-cloud models on simulated stereo views: `pointobs.pt` (PointObsNet, `lrn/pointenc.py`), `objectnet.pt` (ObjectNet, `lrn/objects.py`), `attend.pt` (attention attribution, `lrn/attend.py`) | v0, v1 | see each module | 43.1 k, 43.5 k, 5.3 k |

To rebuild a process model, use the command in the README's "Train it" (for example
`python -m lrn.train --seed 0 --world v1` for `v3/v3_s0.pt`). Training is deterministic on a CPU for
a given seed (`tests/test_lrn.py::test_training_is_reproducible`): retrained on 22 Oct 2026 with that
command (macOS, Apple silicon, torch 2.14), `v3_s0` came out with bit-identical weights, the same
validation curve and the same kept step (19,500) as the shipped file trained in September.
