"""Experiment E6 (papers/self-training-physical-ai): real cube tosses with ground truth.

    python -m lrn.e6 twins --seed 0 [--hybrid]     # a twin (or the hybrid's network), 2-4 h each, no data
    python -m lrn.e6 run PATH/TO/contact-nets      # the arms (after the twins) -> out/results/e6.json
    python -m lrn.e6 report [--publish]            # the tables and the predictions
    python -m lrn.e6 view PATH/TO/contact-nets     # four test tosses in Rerun -> out/e6_tosses.rrd

The ContactNets tosses (lrn/toss.py) scored the way the pre-registration (plan.md, E6) set: the loop's
forecast 0.1 s and 0.25 s ahead from every observed step after 10 settling steps, against the tracked
position; each model's noise scale tuned on the validation tosses; paired bootstrap over test tosses;
impact windows (a jump in tracked velocity inside the forecast window) apart from the rest. The twins
(`e6_twin_s*`, `e6_hybrid_s*`, seeds 0 and 1) are trained first with v3's recipe on
`toss.simulate_tosses` (`twins`; they can run in parallel).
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
        from .toss import scene, touch_offset
        k = d["split"] == part
        self.z = torch.from_numpy(d["pos"][k])
        self.seen = torch.from_numpy(d["seen"][k])
        self.depth = torch.from_numpy(d["depth"][k])
        self.orient = torch.from_numpy(touch_offset(d["quat"][k]))      # E8: where the cube will touch
        self.impact = d["impact"][k]
        self.length = d["length"][k]
        self.scene = torch.from_numpy(np.repeat(scene()[None], k.sum(), axis=0))

    def errors(self, pred, kw: dict, oriented: bool = False) -> dict:
        """Per horizon: per toss, the forecast errors (m) from every scored step, and whether each
        forecast's window holds an impact."""
        B, F, _ = self.z.shape
        R = torch.full((B, 3), SIGMA_TRACK ** 2)
        ori = getattr(pred, "reads_orient", False)
        trk = Tracker(pred, self.z[:, :1].expand(B, T, 3).clone(), self.scene, **kw,
                      orient=self.orient[:, 0] if ori else None)
        trk.reset(torch.arange(B), self.z[:, 0], R)
        unseen = torch.zeros(B, dtype=torch.bool)
        out = {h: ([[] for _ in range(B)], [[] for _ in range(B)]) for h in HORIZONS}
        with torch.no_grad():
            for f in range(1, F):
                if oriented:
                    trk.r_support = self.depth[:, f - 1]
                trk.predict()
                trk.correct(self.z[:, f], self.seen[:, f], R, o=self.orient[:, f] if ori else None)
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

    def paths(self, pred, kw: dict, oriented: bool = False, h: int = 15) -> np.ndarray:
        """(B, F, h, 3) the forecast path from every step (NaN where none is scored)."""
        B, F, _ = self.z.shape
        R = torch.full((B, 3), SIGMA_TRACK ** 2)
        ori = getattr(pred, "reads_orient", False)
        trk = Tracker(pred, self.z[:, :1].expand(B, T, 3).clone(), self.scene, **kw,
                      orient=self.orient[:, 0] if ori else None)
        trk.reset(torch.arange(B), self.z[:, 0], R)
        unseen = torch.zeros(B, dtype=torch.bool)
        out = np.full((B, F, h, 3), np.nan, np.float32)
        with torch.no_grad():
            for f in range(1, F):
                if oriented:
                    trk.r_support = self.depth[:, f - 1]
                trk.predict()
                trk.correct(self.z[:, f], self.seen[:, f], R, o=self.orient[:, f] if ori else None)
                if f < WARMUP:
                    continue
                c = _clone(trk)
                if oriented:
                    c.r_support = self.depth[:, f]
                for k in range(h):
                    c.predict()
                    c.correct(c.p, unseen)
                    out[:, f, k] = c.p.numpy()
                out[f >= self.length, f] = np.nan
        return out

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
                              torch.zeros(len(tr.z), dtype=torch.long), tr.depth if oriented else None,
                              orient=tr.orient)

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


# --- viewer --------------------------------------------------------------------------------------

VIEW_COLOURS = {"constant velocity": (150, 150, 150), "v3 s0": (80, 140, 255), "twin s0": (250, 170, 40),
                "self-trained s0": (60, 200, 120), "anchored s0": (190, 90, 230)}
VIEW_CHECKPOINTS = {"v3 s0": CHECKPOINTS / "v3_s0.pt", "twin s0": OUT / "models" / "e6_twin_s0.pt",
                    "self-trained s0": OUT / "models" / "e6_self_s0.pt",
                    "anchored s0": OUT / "models" / "e6_anchored_s0.pt"}


def save_rerun(root: Path, out: Path, n: int = 4) -> None:
    """The n longest test tosses among those with at least 3 impacts, side by side on one timeline
    (60 Hz): the tracked cube (its pose, a trail, a flash at each impact) and each model's 0.25 s
    forecast path; one error plot per toss. Models neither finished (a .json) nor scored by E6 are left
    out; each model's noise scale is the one E6 tuned (4 if E6 has not scored it)."""
    import rerun as rr

    from .toss import HALF, load
    d = load(root)
    test = Tosses(d, "test")
    lively = np.flatnonzero(test.impact.sum(1) >= 3)
    pick = lively[np.argsort(-test.length[lively], kind="stable")[:n]]
    tuned = json.loads(RESULTS.read_text())["rows"] if RESULTS.exists() else {}
    models = {"constant velocity": ConstantVelocity()}
    done = lambda k, p: p.with_suffix(".json").exists() or p.parent == CHECKPOINTS or k in tuned  # noqa: E731
    models.update({k: load_ck(p) for k, p in VIEW_CHECKPOINTS.items() if p.exists() and done(k, p)})
    paths = {}
    for k, m in models.items():
        key = "sigma_a" if k == "constant velocity" else "q_scale"
        kw = noise_kw(key, tuned.get(k, {}).get(key, 10 if key == "sigma_a" else 4.0))
        paths[k] = test.paths(m, kw, oriented="oriented" in k)[pick]
        print(f"{k}: forecast paths for {len(pick)} tosses", flush=True)
    i_test = np.flatnonzero(d["split"] == "test")[pick]
    import rerun.blueprint as rrb
    gap = 0.9                                          # m between the tosses' tables
    span = gap * (len(pick) - 1)
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/world", name="real cube tosses (test set)",
                              eye_controls=rrb.EyeControls3D(position=(-1.1, -0.6, 0.65), eye_up=(0, 0, 1),
                                                             look_target=(0.0, span / 2, 0.05))),
            rrb.Vertical(*[rrb.TimeSeriesView(origin=f"/forecast_error_mm/toss_{t}",
                                              name=f"toss {t}: 0.25 s forecast error (mm)",
                                              axis_y=rrb.ScalarAxis(range=(0, 150))) for t in i_test],
                         rrb.TextDocumentView(origin="/info", name="how to read")),
            column_shares=[3, 1]),
        rrb.TimePanel(state="expanded"), rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"))
    rr.init("lerealitynet_e6_tosses")
    out.parent.mkdir(parents=True, exist_ok=True)
    rr.save(str(out), default_blueprint=blueprint)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    legend = "\n".join(f"- **{k}**: rgb{VIEW_COLOURS[k]}" for k in paths)
    rr.log("info", rr.TextDocument(
        "Real tosses of a 10.5 cm cube (the ContactNets dataset, test set), tracked at 148 Hz and shown at "
        "60 Hz: the white box is the tracked cube, the white line its last 0.5 s, a red dot an impact. Each "
        "coloured line is a model's forecast of the next 0.25 s from the current frame, made inside the "
        "Kalman loop from the positions seen so far; the plots show each forecast's error when its target "
        f"frame arrives.\n\n{legend}", media_type=rr.MediaType.MARKDOWN), static=True)
    offsets = [np.array([0.0, gap * j, 0.0], np.float32) for j in range(len(pick))]
    for t in i_test:                                     # each model's plot in its 3D colour
        for k in paths:
            rr.log(f"forecast_error_mm/toss_{t}/{k.replace(' ', '_')}",
                   rr.SeriesLines(colors=[VIEW_COLOURS[k]], names=[k], widths=[2.0]), static=True)
    for j, o in enumerate(offsets):
        table = rr.Boxes3D(centers=[o + (-0.1, 0, -0.005)], half_sizes=[(0.55, 0.4, 0.005)],
                           colors=[(120, 90, 60, 90)], fill_mode="solid")
        rr.log(f"world/toss_{i_test[j]}/table", table, static=True)
    for f in range(int(test.length[pick].max())):
        rr.set_time("frame", sequence=f)
        for j, b in enumerate(pick):
            base, o = f"world/toss_{i_test[j]}", offsets[j]
            if f >= test.length[b]:
                continue
            q = test_quat(d, b, f, "test")
            rr.log(f"{base}/cube", rr.Boxes3D(centers=[test.z[b, f].numpy() + o], half_sizes=[(HALF,) * 3],
                                              quaternions=[rr.Quaternion(xyzw=[q[1], q[2], q[3], q[0]])],
                                              colors=[(245, 245, 245, 150)], fill_mode="solid"))
            trail = test.z[b, max(0, f - 30):f + 1].numpy() + o
            if len(trail) > 1:
                rr.log(f"{base}/trail", rr.LineStrips3D([trail], colors=[(250, 250, 250)], radii=0.003))
            if test.impact[b, f]:
                flash = rr.Points3D([trail[-1] - (0, 0, HALF)], colors=[(255, 60, 60)], radii=0.02)
                rr.log(f"{base}/impact", flash)
            else:
                rr.log(f"{base}/impact", rr.Clear(recursive=False))
            for k, pth in paths.items():
                p = pth[j, f]
                if np.isnan(p).any():
                    continue
                name = k.replace(" ", "_")
                rr.log(f"{base}/{name}", rr.LineStrips3D([p + o], colors=[VIEW_COLOURS[k]], radii=0.006))
                rr.log(f"{base}/{name}_end", rr.Points3D([p[-1] + o], colors=[VIEW_COLOURS[k]], radii=0.014))
            for k, pth in paths.items():
                g = f - pth.shape[2]                       # the forecast that targeted this frame
                if g >= 0 and not np.isnan(pth[j, g]).any():
                    err = float(np.linalg.norm(pth[j, g, -1] - test.z[b, f].numpy())) * 1e3
                    rr.log(f"forecast_error_mm/toss_{i_test[j]}/{k.replace(' ', '_')}", rr.Scalars(err))
    rr.disconnect()
    print(f"-> {out}  (open with: rerun {out})")


def test_quat(d: dict, b: int, f: int, part: str) -> np.ndarray:
    """The tracked orientation of the b-th toss of a part at frame f (real part first)."""
    return d["quat"][np.flatnonzero(d["split"] == part)[b], f]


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


def twins(seed: int, hybrid: bool, tag: str | None = None) -> None:
    """The designer's twin of the rig: v3's recipe (world v1, 20k steps) on simulated tosses; the
    hybrid's network is the same with the contact layer and its resting threshold in the loop."""
    from .toss import simulate_tosses
    from .train import train
    extra = {"contacts": True, "contact_rest": True} if hybrid else {}
    tag = tag or f"e6_{'hybrid' if hybrid else 'twin'}_s{seed}"
    train(seed=seed, world="v1", train_episodes=simulate_tosses(16000, seed=0),
          val_episodes=simulate_tosses(2000, seed=1), tag=tag, **extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("twins", "run", "report", "view"))
    ap.add_argument("root", nargs="?", help="a clone of github.com/DAIRLab/contact-nets")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--save", default=str(OUT / "e6_tosses.rrd"), help="view: the recording to write")
    ap.add_argument("--seed", type=int, default=0, help="twins: the seed")
    ap.add_argument("--hybrid", action="store_true", help="twins: the hybrid's (contacts in the loop)")
    ap.add_argument("--tag", help="twins: another name for the model (to check a rebuild)")
    a = ap.parse_args()
    if a.what == "twins":
        twins(a.seed, a.hybrid, a.tag)
        return
    if a.what == "view":
        save_rerun(Path(a.root), Path(a.save))
        return
    if a.what == "run":
        rep = run(Path(a.root))
        if not rep.get("complete"):
            return
    report(a.publish)


if __name__ == "__main__":
    main()
