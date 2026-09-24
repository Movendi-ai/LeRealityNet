"""A guided tour of the reality-model loop, one body, one frame at a time.

    python examples/tour.py                 # about 1 s on a laptop CPU, uses the shipped v2.1 checkpoint

A box is dropped onto the belt. We hide it for half a second, then push it (without telling the
model). Every few frames the tour prints what the model believes: where the box is, how sure it is,
and how surprised it was by the last observation (NIS: about 3 is ordinary for 3 axes; above 11.3
is outside the 99 % gate).
"""
import torch

from lrn import sim
from lrn.data import EpisodeSet
from lrn.loop import GATE_99, Tracker
from lrn.model import default_checkpoint, load
from lrn.predict import SIGMA_OBS, T
from lrn.sim import S

torch.set_grad_enabled(False)

# 1. The world: one trajectory with one unannounced push. Pick one that is airborne at the start.
ep = sim.simulate(64, frames=180, seed=21, kick_frac=1.0, kick_frames=(120, 121))
i = next(k for k in range(64) if not ep.contact[k, T:T + 10].any())
es = EpisodeSet(ep, torch.device("cpu"), noise_seed=7)
sc = ep.scene[i]
print(f"trajectory {i}: hidden gravity {sc[S['g']]:.1f} m/s², belt {sc[S['vb']]:.2f} m/s, "
      f"restitution {sc[S['e']]:.2f}; push at frame {ep.kick_frame[i]} (not announced)")

# 2. The model and the loop: the tracker burns its memory in over the first 32 observed frames.
net = load(default_checkpoint(), torch.device("cpu"))
obs = es.obs[i:i + 1]
trk = Tracker(net, obs[:, :T], es.scene[i:i + 1], q_scale=2.0)
hidden = range(70, 100)                                   # 0.5 s occlusion

print(f"\n{'frame':>5s} {'seen':>5s} {'truth z mm':>10s} {'estimate z mm':>13s} {'error mm':>8s} "
      f"{'sigma mm':>8s} {'NIS':>7s}")
for f in range(T, 150):
    trk.predict()                                         # predict
    seen = f not in hidden
    nis = trk.nis(obs[:, f]).item()                       # compare (NIS: the surprise)
    trk.correct(obs[:, f], torch.tensor([seen]))          # correct, or persist when hidden
    if f % 5 == 0 or f in (70, 100, int(ep.kick_frame[i]), int(ep.kick_frame[i]) + 1):
        err = (trk.p[0] - es.pos[i, f]).norm().item() * 1e3
        sig = (trk.P00[0] + SIGMA_OBS ** 2).sqrt().max().item() * 1e3
        flag = "  <- surprise" if seen and nis > GATE_99 else ""
        print(f"{f:5d} {'yes' if seen else 'no':>5s} {es.pos[i, f, 2].item() * 1e3:10.1f} "
              f"{trk.p[0, 2].item() * 1e3:13.1f} {err:8.1f} {sig:8.1f} "
              f"{nis if seen else float('nan'):7.1f}{flag}")

print("\nWhile hidden (frames 70-99) the model persists the box on prediction alone; its sigma grows.")
print("At frame 100 the box reappears close to where the model expected it: identity is kept.")
print("At the push the observation is far outside the prediction: the model is surprised,")
print("and then it corrects. Landings and bounces, which it knows, do not surprise it.")
