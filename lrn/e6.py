"""Experiment E6 (papers/self-training-physical-ai): real cube tosses with ground truth.

    python -m lrn.e6 run PATH/TO/contact-nets      # the arms (after the twins) -> out/results/e6.json
    python -m lrn.e6 report [--publish]            # the tables and the predictions

The ContactNets tosses (lrn/toss.py) scored the way the pre-registration (plan.md, E6) set: the loop's
forecast 0.1 s and 0.25 s ahead from every observed step after 10 settling steps, against the tracked
position; each model's noise scale tuned on the validation tosses; paired bootstrap over test tosses;
impact windows (a jump in tracked velocity inside the forecast window) apart from the rest. The twins
(`e6_twin_s*`, `e6_hybrid_s*`) are trained first with v3's recipe on `toss.simulate_tosses`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .loop import Tracker
from .model import CHECKPOINTS, OUT, load
from .predict import Ballistic, ConstantVelocity, T
from .take import _clone
from .tracklets import Q_SCALE_GRID, SIGMA_A_GRID, noise_kw, paired_bootstrap

HORIZONS = (6, 15)             # model steps: 0.1 s and 0.25 s at 60 Hz (0.25 s is the primary)
WARMUP = 10                    # observed steps before the first forecast
SIGMA_TRACK = 0.001            # m: the tracked position's assumed std
SEEDS = (0, 1)
RESULTS = OUT / "results" / "e6.json"


class Tosses:
    """One part of the split as tensors, and the loop run over it."""

    def __init__(self, d: dict, part: str):
        from .toss import scene
        k = d["split"] == part
        self.z = torch.from_numpy(d["pos"][k])
        self.seen = torch.from_numpy(d["seen"][k])
        self.depth = torch.from_numpy(d["depth"][k])
        self.impact = d["impact"][k]
        self.length = d["length"][k]
        self.scene = torch.from_numpy(np.repeat(scene()[None], k.sum(), axis=0))

    def errors(self, pred, kw: dict, oriented: bool = False) -> dict:
        """Per horizon: per toss, the forecast errors (m) from every scored step, and whether each
        forecast's window holds an impact."""
        B, F, _ = self.z.shape
        R = torch.full((B, 3), SIGMA_TRACK ** 2)
        trk = Tracker(pred, self.z[:, :1].expand(B, T, 3).clone(), self.scene, **kw)
        trk.reset(torch.arange(B), self.z[:, 0], R)
        unseen = torch.zeros(B, dtype=torch.bool)
        out = {h: ([[] for _ in range(B)], [[] for _ in range(B)]) for h in HORIZONS}
        with torch.no_grad():
            for f in range(1, F):
                if oriented:
                    trk.r_support = self.depth[:, f - 1]
                trk.predict()
                trk.correct(self.z[:, f], self.seen[:, f], R)
                if f < WARMUP:
                    continue
                for h in HORIZONS:
                    rows = np.flatnonzero(f + h < self.length)
                    if not len(rows):
                        continue
                    c = _clone(trk)
                    if oriented:
                        c.r_support = self.depth[:, f]
                    for _ in range(h):
                        c.predict()
                        c.correct(c.p, unseen)
                    e = (c.p - self.z[:, f + h]).norm(dim=-1).numpy()
                    for b in rows:
                        out[h][0][b].append(float(e[b]))
                        out[h][1][b].append(bool(self.impact[b, f + 1:f + h + 1].any()))
        return {h: {"errors": err, "impact": imp} for h, (err, imp) in out.items()}

    def p50(self, pred, kw: dict, oriented: bool = False, h: int = 15) -> float:
        e = self.errors(pred, kw, oriented)[h]["errors"]
        return float(np.median(np.concatenate([x for x in e if x]))) * 1e3


class TossObs:
    """The training tosses as a self-supervised dataset (the RealData interface of lrn.train and
    lrn.selfsup), early stopping on the validation tosses at each candidate's best noise scale."""

    def __init__(self, d: dict, oriented: bool = False):
        from .selfsup import Sequences
        tr = Tosses(d, "train")
        self.val, self.oriented = Tosses(d, "val"), oriented
        self.seqs = Sequences(tr.z, torch.full(tr.z.shape, SIGMA_TRACK ** 2), tr.seen, tr.scene, 1,
                              torch.zeros(len(tr.z), dtype=torch.long), tr.depth if oriented else None)

    def __repr__(self) -> str:
        return f"cube tosses: {len(self.seqs)} training, {len(self.val.z)} validation"

    def validate(self, net) -> float:
        return min(self.val.p50(net, noise_kw("q_scale", q), self.oriented) for q in Q_SCALE_GRID)


def score(pred, d: dict, oriented: bool = False) -> dict:
    """The noise scale tuned on the validation tosses (0.25 s median), then the test errors."""
    cv = not getattr(pred, "recurrent", False)
    key, grid = ("sigma_a", SIGMA_A_GRID) if cv else ("q_scale", Q_SCALE_GRID)
    val, test = Tosses(d, "val"), Tosses(d, "test")
    best = min(grid, key=lambda g: val.p50(pred, noise_kw(key, g), oriented))
    return {key: best, **{str(h): r for h, r in test.errors(pred, noise_kw(key, best), oriented).items()}}


def finished(tag: str) -> bool:
    return (OUT / "models" / f"{tag}.json").exists()


def run(root: Path) -> dict:
    from .selfsup import E_LOGIT_DEFAULT, fine_tune, from_sim
    from .toss import HALF, load, simulate_tosses
    from .train import train
    d = load(root)
    rep = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"rows": {}, "params": {}}

    def save():
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(rep))

    def arm(name, make, oriented=False):
        if name not in rep["rows"]:
            torch.set_grad_enabled(True)
            net = make()
            torch.set_grad_enabled(False)
            rep["rows"][name] = score(net, d, oriented)
            p50 = np.median(np.concatenate(rep["rows"][name]["15"]["errors"])) * 1e3
            print(f"{name}: p50 0.25 s {p50:.1f} mm", flush=True)
            save()

    arm("constant velocity", ConstantVelocity)
    arm("ballistic, g given", Ballistic)
    for s in SEEDS:
        arm(f"v3 s{s}", lambda s=s: load_ck(CHECKPOINTS / f"v3_s{s}.pt"))
    for s in SEEDS:
        for tag in (f"e6_twin_s{s}", f"e6_hybrid_s{s}"):
            if not finished(tag):
                print(f"{tag} still training: the twins' arms wait", flush=True)
                return rep
    obs = TossObs(d)
    rest = d["pos"][d["split"] == "train"][:, :, 2]
    sup0 = float(np.median(np.quantile(rest, 0.2, axis=1))) - HALF         # E5's rule: the resting height
    for s in SEEDS:
        arm(f"twin s{s}", lambda s=s: load_ck(OUT / "models" / f"e6_twin_s{s}.pt"))

        def self_trained(s=s):
            train(seed=s, steps=6000, world="v1", n_train=500, eval_every=250, real_data=obs, sim_weight=0.0,
                  real_weight=1.0, real_batch=64, tag=f"e6_self_s{s}")
            return load_ck(OUT / "models" / f"e6_self_s{s}.pt")
        arm(f"self-trained s{s}", self_trained)

        def anchored(s=s):
            mix = from_sim(simulate_tosses(2000, seed=0), noise=SIGMA_TRACK, every=1)
            net, _ = fine_tune(str(OUT / "models" / f"e6_twin_s{s}.pt"), obs.seqs, steps=2000, batch=64,
                               lr=1e-4, seed=s, tag=f"e6_anchored_s{s}", validate=obs.validate, every=250,
                               mix=mix, mix_weight=1.0)
            return net
        arm(f"anchored s{s}", anchored)
        for oriented in (False, True):
            kind = "oriented" if oriented else "flat"
            o = TossObs(d, oriented)

            def hybrid(s=s, kind=kind, o=o):
                init = torch.tensor([[E_LOGIT_DEFAULT, E_LOGIT_DEFAULT, 0.0, 100 * sup0]])
                net, _ = fine_tune(str(OUT / "models" / f"e6_hybrid_s{s}.pt"), o.seqs, steps=600, batch=64,
                                   lr=2e-2, seed=0, tag=f"e6_hybrid_{kind}_s{s}", validate=o.validate,
                                   every=100, mode="contact", phys_init=init)
                t = net.e_table[0].detach()
                rep["params"][f"hybrid {kind} s{s}"] = {
                    "e_support": float(torch.sigmoid(t[1])), "support_offset_mm": float(10 * t[3])}
                return net
            arm(f"hybrid {kind} s{s}", hybrid, oriented)
    rep["complete"] = True
    save()
    return rep


def load_ck(path: Path):
    return load(str(path), torch.device("cpu"))


# --- report --------------------------------------------------------------------------------------

def tables(rep: dict) -> dict:
    """Per arm and horizon: p50 overall, and on impact windows and the rest (0.25 s)."""
    out = {}
    for k, r in rep["rows"].items():
        row = {}
        for h in HORIZONS:
            e = [np.asarray(x) for x in r[str(h)]["errors"]]
            m = [np.asarray(x, bool) for x in r[str(h)]["impact"]]
            cat, mc = np.concatenate([x for x in e if len(x)]) * 1e3, np.concatenate([x for x in m if len(x)])
            row[h] = {"all": float(np.median(cat)), "impact": float(np.median(cat[mc])),
                      "rest": float(np.median(cat[~mc])), "n": int(len(cat)), "n_impact": int(mc.sum())}
        out[k] = row
    return out


def paired(rep: dict, a: str, b: str, h: int = 15, sel: str = "all") -> list[float]:
    """The 95 % interval of b's p50 minus a's, paired over test tosses (mm; negative: b is better)."""
    def errs(k):
        r = rep["rows"][k][str(h)]
        es = [np.asarray(x) for x in r["errors"]]
        ms = [np.asarray(x, bool) for x in r["impact"]]
        keep = {"all": lambda m: np.ones_like(m), "impact": lambda m: m, "rest": lambda m: ~m}[sel]
        return [e[keep(m)] if len(e) else e for e, m in zip(es, ms, strict=True)]
    return paired_bootstrap(errs(a), errs(b))["p50_diff_ci_mm"]


def verdicts(rep: dict) -> dict:
    below = lambda ci: ci[1] < 0                                                   # noqa: E731
    not_above = lambda ci: ci[0] <= 0                                              # noqa: E731
    return {
        "1 self-trained beats the twin at 0.25 s (both seeds)":
            all(below(paired(rep, f"twin s{s}", f"self-trained s{s}")) for s in SEEDS),
        "2 anchored beats the twin at 0.25 s (both seeds)":
            all(below(paired(rep, f"twin s{s}", f"anchored s{s}")) for s in SEEDS),
        "3 oriented contacts beat flat ones on impact windows, not worse on the rest (both seeds)":
            all(below(paired(rep, f"hybrid flat s{s}", f"hybrid oriented s{s}", sel="impact"))
                and not_above(paired(rep, f"hybrid flat s{s}", f"hybrid oriented s{s}", sel="rest"))
                for s in SEEDS),
        "4 oriented contacts tie or beat self-training on impact windows (one pair at least)":
            any(not_above(paired(rep, f"self-trained s{t}", f"hybrid oriented s{s}", sel="impact"))
                for s in SEEDS for t in SEEDS),
        "5 the toss twin beats v3 at 0.25 s (both seeds)":
            all(below(paired(rep, f"v3 s{s}", f"twin s{s}")) for s in SEEDS)}


def report(publish: bool) -> None:
    rep = json.loads(RESULTS.read_text())
    tb = tables(rep)
    ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"                                  # noqa: E731
    L = ["# E6: real cube tosses with ground truth", "",
         "Generated by `python -m lrn.e6 report`. Pre-registered in "
         "`papers/self-training-physical-ai/experiments/plan.md` (E6). The ContactNets tosses (DAIR lab; "
         "82 test tosses of a 10.48 cm cube, tracked at 148 Hz, resampled to 60 Hz): the loop's forecast "
         "error against the tracked position, median (mm), 0.1 s and 0.25 s ahead; at 0.25 s also on the "
         "windows that hold an impact and on the rest. Noise scale tuned on the validation tosses.", "",
         "| model | 0.1 s | 0.25 s | 0.25 s, impact windows | 0.25 s, the rest |", "|---|---|---|---|---|"]
    for k, r in tb.items():
        L.append(f"| {k} | {r[6]['all']:.1f} | {r[15]['all']:.1f} | {r[15]['impact']:.1f} | "
                 f"{r[15]['rest']:.1f} |")
    n = next(iter(tb.values()))[15]
    L += ["", f"0.25 s forecasts: {n['n']} ({n['n_impact']} on impact windows).", "",
          "Paired differences at 0.25 s (95 % intervals over test tosses, mm; negative: the second is "
          "better):", ""]
    pairs = [(f"twin s{s}", f"self-trained s{s}", "all") for s in SEEDS] + \
            [(f"twin s{s}", f"anchored s{s}", "all") for s in SEEDS] + \
            [(f"hybrid flat s{s}", f"hybrid oriented s{s}", w) for s in SEEDS for w in ("impact", "rest")] + \
            [(f"self-trained s{s}", f"hybrid oriented s{s}", "impact") for s in SEEDS] + \
            [(f"v3 s{s}", f"twin s{s}", "all") for s in SEEDS]
    for a, b, sel in pairs:
        where = "" if sel == "all" else f", {sel} windows"
        L.append(f"- {b} vs {a}{where}: {ci(paired(rep, a, b, sel=sel))}")
    if rep.get("params"):
        L += ["", "Identified contact parameters (training tosses): " + "; ".join(
            f"{k}: restitution {p['e_support']:.2f}, support offset {p['support_offset_mm']:.1f} mm"
            for k, p in rep["params"].items()) + "."]
    L += ["", "**Predictions** (set before the runs):", ""] + [
        f"- {k}: **{'holds' if x else 'fails'}**" for k, x in verdicts(rep).items()]
    md = (Path(__file__).resolve().parent.parent / "docs" if publish else OUT / "results") / "results_e6.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "report"))
    ap.add_argument("root", nargs="?", help="a clone of github.com/DAIRLab/contact-nets")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    if a.what == "run":
        rep = run(Path(a.root))
        if not rep.get("complete"):
            return
    report(a.publish)


if __name__ == "__main__":
    main()
