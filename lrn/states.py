"""Motion states from the model's memory: static, carried, moving on the support, airborne.

    python -m lrn.states --model out/models/v3_s0.pt --world v1

A reality model should know what each object is doing, not only where it will be. Four states,
per frame, from the simulator's truth:
  static      on a support, slower than 2 cm/s;
  carried     on a support and moving with it (within 2 cm/s of the surface's velocity: riding
              the belt);
  moving      on a support and moving relative to it (sliding, or rolling: a rolling sphere keeps
              a speed of its own relative to the belt);
  airborne    not touching a support.
"carried" vs "moving" needs the belt's speed, which is hidden: it has to be inferred.

Two classifiers (multinomial logistic regression, fit on half the trajectories, scored on the
other half) read either the filter's state only (velocity, speed, height above the support,
shape) or that plus the model's 64-float memory h. The gap is what the memory knows that the
filter's state does not.
"""
from __future__ import annotations

import argparse
import json

import torch

from . import sim
from .data import EpisodeSet
from .loop import Tracker
from .model import OUT, load, output_paths
from .predict import T, height_above_support
from .sim import S

STATES = ("static", "carried", "moving", "airborne")
STILL = 0.02            # m/s


def truth_states(ep: sim.Episodes) -> torch.Tensor:
    """(N, F) state index per frame, from the true positions and contacts."""
    pos = torch.from_numpy(ep.pos)
    v = torch.zeros_like(pos)
    v[:, 1:] = (pos[:, 1:] - pos[:, :-1]) * sim.FPS
    sc = torch.from_numpy(ep.scene)
    on_belt = pos[..., 0] < sc[:, None, S["x_end"]]
    u = torch.where(on_belt, sc[:, None, S["vb"]], torch.zeros_like(on_belt, dtype=pos.dtype))
    speed = v[..., :2].norm(dim=-1)
    rel = torch.stack([v[..., 0] - u, v[..., 1]], -1).norm(dim=-1)
    c = torch.from_numpy(ep.contact)
    st = torch.full(c.shape, STATES.index("airborne"))
    st[c] = STATES.index("moving")
    st[c & (rel < STILL)] = STATES.index("carried")
    st[c & (speed < STILL)] = STATES.index("static")
    return st


def collect(net, es: EpisodeSet, ep: sim.Episodes, every: int = 5) -> tuple:
    """Run the loop over every trajectory; sample (filter features, memory, state) every `every` frames."""
    st = truth_states(ep)
    trk = Tracker(net, es.obs[:, :T], es.scene)
    seen = torch.ones(es.n, dtype=torch.bool)
    fx, hs, ys = [], [], []
    with torch.no_grad():
        for f in range(T, es.frames):
            trk.predict()
            trk.correct(es.obs[:, f], seen)
            if f % every == 0 and f >= T + 8:
                hgt = height_above_support(trk.p, es.scene)
                fx.append(torch.cat([trk.v, trk.v[:, :2].norm(dim=1, keepdim=True), hgt[:, None] / 0.1,
                                     es.scene[:, S["shape"]:S["shape"] + 1]], 1))
                hs.append(trk.h.clone())
                ys.append(st[:, f])
    return torch.stack(fx, 1), torch.stack(hs, 1), torch.stack(ys, 1)     # (N, samples, .)


def fit_score(X: torch.Tensor, y: torch.Tensor, steps: int = 400) -> dict:
    """Multinomial logistic regression, trajectories split in half. X (N, S, d), y (N, S)."""
    n = len(X) // 2
    Xtr, ytr = X[:n].reshape(-1, X.shape[-1]), y[:n].reshape(-1)
    Xte, yte = X[n:].reshape(-1, X.shape[-1]), y[n:].reshape(-1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(X.shape[-1], len(STATES), requires_grad=True)
    b = torch.zeros(len(STATES), requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + 1e-4 * (W ** 2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    pred = (Xte @ W + b).argmax(1)
    recall = {s: ((pred == k) & (yte == k)).sum().item() / max((yte == k).sum().item(), 1)
              for k, s in enumerate(STATES)}
    share = {s: (yte == k).float().mean().item() for k, s in enumerate(STATES)}
    return {"accuracy": (pred == yte).float().mean().item(),
            "balanced_accuracy": sum(recall.values()) / len(STATES), "recall": recall, "share": share}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a latent checkpoint")
    ap.add_argument("--world", default="v0", choices=sim.WORLDS)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    ep = sim.simulate(a.n, seed=3, world=a.world)                   # the probe set of lrn.probe
    es = EpisodeSet(ep, torch.device("cpu"), noise_seed=303)
    net = load(a.model, torch.device("cpu"))
    fx, h, y = collect(net, es, ep)
    rows = {"filter state": fit_score(fx, y), "filter state + memory h": fit_score(torch.cat([fx, h], -1), y)}
    for k, r in rows.items():
        print(f"{k:>24s}: accuracy {r['accuracy']:.3f} balanced {r['balanced_accuracy']:.3f} recall "
              + " ".join(f"{s} {v:.3f}" for s, v in r["recall"].items()), flush=True)
    name = "states" if a.world == "v0" else f"states_{a.world}"
    js, md = output_paths(a.publish, name)
    js.write_text(json.dumps({"harness": "lrn.states", "model": a.model, "world": a.world, "n": a.n,
                              "rows": rows}, indent=1))
    share = rows["filter state"]["share"]
    L = [f"# Motion states from the model's memory (world {a.world})", "",
         f"Generated by `python -m lrn.states` (model `{a.model}`); {a.n} trajectories (sim seed 3), "
         "sampled every 5 frames after the loop has settled; logistic regression fit on half the "
         "trajectories, scored on the other half. Share of the test samples: "
         + ", ".join(f"{s} {v * 100:.0f} %" for s, v in share.items()) + ".", "",
         "| features | accuracy | balanced accuracy | " + " | ".join(f"recall {s}" for s in STATES) + " |",
         "|---|---|---|" + "---|" * len(STATES)]
    for k, r in rows.items():
        L.append(f"| {k} | {r['accuracy']:.3f} | {r['balanced_accuracy']:.3f} | "
                 + " | ".join(f"{r['recall'][s]:.3f}" for s in STATES) + " |")
    md.write_text("\n".join(L) + "\n")
    print(f"-> {js.relative_to(OUT.parent)}, {md.relative_to(OUT.parent)}")


if __name__ == "__main__":
    main()
