import numpy as np
import torch

from lrn import sim
from lrn.data import REGIMES, EpisodeSet
from lrn.model import DynamicsNet
from lrn.predict import (
    N_IN,
    Ballistic,
    ConstantVelocity,
    QuadraticFit,
    features,
    gaussian_nll,
    ls_velocity,
    rollout,
)
from lrn.sim import DT, S

CPU = torch.device("cpu")


def test_sim_shapes_and_bounds():
    ep = sim.simulate(200, frames=120, seed=3)
    assert ep.pos.shape == (200, 120, 3) and ep.contact.shape == (200, 120)
    low = ep.pos[..., 2] - ep.scene[:, None, S["hz"]]
    sup = np.where(ep.pos[..., 0] < ep.scene[:, None, S["x_end"]], 0.0, ep.scene[:, None, S["z_floor"]])
    assert (low >= sup - 1e-4).all()          # never below the support under it
    assert ep.contact[:, -1].mean() > 0.8     # most bodies have settled after 2 s


def test_free_flight_is_a_parabola_at_the_trajectory_g():
    ep = sim.simulate(500, frames=40, seed=4)
    free = ~ep.contact[:, 4:15].any(1)
    z = ep.pos[free, 5:15, 2].astype(np.float64)
    acc = (z[:, 2:] - 2 * z[:, 1:-1] + z[:, :-2]) / DT ** 2
    np.testing.assert_allclose(acc.mean(1), -ep.scene[free, S["g"]], rtol=1e-3, atol=0.05)


def test_resting_body_stays_and_rides_the_belt():
    sc = np.zeros((1, len(sim.SCENE_COLS)))
    sc[0, [S["x_end"], S["z_floor"], S["hx"], S["hy"], S["hz"], S["g"], S["vb"], S["e"], S["mu"]]] = \
        [10.0, -0.5, 0.02, 0.02, 0.02, 9.81, 0.5, 0.3, 0.5]
    p, v = np.array([[0.0, 0.0, 0.02]]), np.zeros((1, 3))
    for _ in range(240 * 2):
        sim.step(p, v, sc, DT / sim.SUBSTEPS)
    assert abs(p[0, 2] - 0.02) < 1e-9 and abs(v[0, 0] - 0.5) < 1e-6


def test_cv_and_ballistic_are_exact_on_their_own_worlds():
    t = torch.arange(32, dtype=torch.float32)[None, :, None] * DT
    scene = torch.zeros(1, len(sim.SCENE_COLS))
    scene[0, S["x_end"]], scene[0, S["z_floor"]], scene[0, S["hz"]], scene[0, S["g"]] = 5.0, -1.0, 0.05, 9.0
    v0 = torch.tensor([[[1.0, -0.5, 0.2]]])
    hist = torch.tensor([[[0.0, 0.0, 10.0]]]) + v0 * t
    mean, sig = rollout(ConstantVelocity(), hist, scene, 5)
    assert sig is None
    torch.testing.assert_close(ls_velocity(hist), v0[:, 0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mean[0, -1], hist[0, -1] + v0[0, 0] * 5 * DT, atol=1e-4, rtol=1e-4)
    # ballistic: a body falling at g = 9 m/s^2 high above the belt; the gravity-corrected fit
    # recovers the current velocity exactly, so the rollout is exact
    g = torch.tensor([0, 0, -9.0])
    hist = torch.tensor([[[0.0, 0.0, 10.0]]]) + v0 * t + 0.5 * g * t * t
    mean, _ = rollout(Ballistic(), hist, scene, 10)
    t_now = 31 * DT
    v_now = v0[0, 0] + g * t_now
    exact = hist[0, -1] + v_now * 10 * DT + 0.5 * g * (10 * DT) ** 2
    assert (mean[0, -1] - exact).norm() < 1e-4


def test_model_features_rollout_and_loss_are_finite():
    es = EpisodeSet(sim.simulate(64, frames=90, seed=5), CPU)
    traj, t = es.sample_index(32, torch.Generator().manual_seed(0))
    b = es.batch(traj, t, 8)
    assert features(b.hist[:, -8:], b.scene).shape == (32, N_IN)
    for g_given in (False, True):
        net = DynamicsNet(g_given=g_given)
        mean, sig = rollout(net, b.hist, b.scene, 8)
        assert mean.shape == sig.shape == (32, 8, 3) and (sig > 0).all()
        loss = gaussian_nll(mean, sig, b.future)
        loss.backward()
        assert torch.isfinite(loss)


def test_untrained_net_is_constant_velocity():
    """The head is zero-initialised: a = 0 and no start correction at step 0, so the rollout starts as
    constant velocity from the 4-frame least-squares velocity."""

    class Cv4:
        def accel(self, hist, v, scene):
            return torch.zeros_like(v), None

    es = EpisodeSet(sim.simulate(32, frames=90, seed=6), CPU, noise_seed=1)
    traj, t = es.sample_index(16, torch.Generator().manual_seed(1))
    b = es.batch(traj, t, 8)
    m_net, _ = rollout(DynamicsNet(), b.hist, b.scene, 8)
    m_cv, _ = rollout(Cv4(), b.hist, b.scene, 8)
    torch.testing.assert_close(m_net, m_cv)


def test_regimes_cover_every_sample():
    es = EpisodeSet(sim.simulate(300, frames=90, seed=7), CPU)
    traj, t = es.sample_index(5000, torch.Generator().manual_seed(2))
    r = es.regime(traj, t, 8)
    counts = torch.bincount(r, minlength=len(REGIMES))
    assert counts.sum() == 5000 and (counts > 0).all()


def test_short_training_run_writes_a_checkpoint(tmp_path, monkeypatch):
    from lrn import train as tr
    monkeypatch.setattr(tr, "OUT", tmp_path)
    rep = tr.train(seed=0, steps=30, batch=128, eval_every=30, device="cpu", n_train=300, n_val=100)
    p50 = rep["curve"][-1]["val_h8_p50_mm"]
    assert (tmp_path / "models" / "learned_s0.pt").exists()
    assert np.isfinite(p50)


def test_viewer_writes_a_recording(tmp_path, monkeypatch):
    import sys

    import pytest
    pytest.importorskip("rerun")
    from lrn import view
    out = tmp_path / "v.rrd"
    monkeypatch.setattr(sys, "argv", ["lrn.view", "--n-test", "200", "--models", "--save", str(out)])
    view.main()
    assert out.stat().st_size > 10_000


def test_no_teleports_and_landing_on_the_belt_keeps_x():
    """Regression: the belt-end wall once caught bodies landing on the belt (61 % of trajectories)
    and moved them to x_end in one substep."""
    ep = sim.simulate(1000, frames=120, seed=8)
    step_x = np.abs(np.diff(ep.pos[..., 0], axis=1)).max()
    assert step_x < 0.12                                  # < 7 m/s along x in any frame
    sc = np.zeros((1, len(sim.SCENE_COLS)))
    sc[0, [S["x_end"], S["z_floor"], S["hx"], S["hy"], S["hz"], S["g"], S["vb"], S["e"], S["mu"]]] = \
        [1.0, -0.5, 0.02, 0.02, 0.02, 9.81, 0.0, 0.3, 0.5]
    p, v = np.array([[-0.5, 0.0, 0.5]]), np.array([[0.0, 0.0, -2.0]])
    for _ in range(240):
        sim.step(p, v, sc, DT / sim.SUBSTEPS)
    assert abs(p[0, 0] + 0.5) < 1e-9 and abs(p[0, 2] - 0.02) < 1e-9


def test_every_sigma_head_has_a_gradient_at_init():
    """Regression: a hard clamp froze the start-position sigma at its bound (coverage 1.00)."""
    es = EpisodeSet(sim.simulate(32, frames=90, seed=9), CPU)
    b = es.batch(*es.sample_index(16, torch.Generator().manual_seed(3)), 30)
    net = DynamicsNet()
    mean, sig = rollout(net, b.hist, b.scene, 30)
    gaussian_nll(mean, sig, b.future).backward()
    g = net.body[-1].bias.grad
    for sl in (slice(3, 6), slice(9, 12), slice(15, 18)):      # log sigma_a, sigma_p, sigma_v
        assert (g[sl].abs() > 0).all()


def test_quadratic_fit_is_exact_on_a_parabola():
    t = torch.arange(32, dtype=torch.float32)[None, :, None] * DT
    p0, v0, a0 = torch.tensor([0.0, 0, 5]), torch.tensor([1.0, 0, 2]), torch.tensor([0.0, 0, -9])
    hist = p0 + v0 * t + 0.5 * a0 * t * t
    mean, sig = rollout(QuadraticFit(), hist, torch.zeros(1, len(sim.SCENE_COLS)), 10)
    tt = 41 * DT
    assert sig is None and (mean[0, -1] - (p0 + v0 * tt + 0.5 * a0 * tt * tt)).norm() < 1e-4


def test_loop_tracks_and_persists():
    """The loop with the constant-velocity model on bodies that move at constant velocity (at rest or
    riding the belt): the filtered error is below the raw observation noise, and after an occlusion
    the body at rest is found again inside the gate."""
    from lrn.loop import persistence, run
    es = EpisodeSet(sim.simulate(400, frames=120, seed=10), CPU, noise_seed=3)
    seen = torch.ones(es.n, es.frames, dtype=torch.bool)
    out = run(ConstantVelocity(), es, seen, q_scale=1.0, sigma_a=1.0)
    p = es.pos[:, 60:]
    c = (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]).norm(dim=-1).amax(1) < 1e-5
    e_post = (out["post"][c, 60:] - es.pos[c, 60:]).norm(dim=-1).median()
    e_obs = (es.obs[c, 60:] - es.pos[c, 60:]).norm(dim=-1).median()
    assert c.sum() > 100 and e_post < 0.75 * e_obs
    rows = persistence(ConstantVelocity(), es, 15, q_scale=1.0, sigma_a=1.0)
    assert rows["rest"]["reacquired"] > 0.85 and rows["belt"]["reacquired"] > 0.8


def test_fixed_filter_noise_ignores_the_model_sigma():
    """model_noise False: the covariance grows with the fixed sigma_a whatever sigma the model gives;
    the mean still follows the model's acceleration."""
    from lrn.loop import Tracker
    from lrn.predict import T

    class Loud:
        def accel(self, hist, v, scene):
            return torch.ones_like(v), torch.full_like(v, 50.0)
    hist = torch.zeros(2, T, 3)
    scene = torch.zeros(2, 1)
    own, fixed = Tracker(Loud(), hist, scene), Tracker(Loud(), hist, scene, sigma_a=1.0, model_noise=False)
    ref = Tracker(ConstantVelocity(), hist, scene, sigma_a=1.0)
    for t in (own, fixed, ref):
        t.predict()
    assert torch.allclose(fixed.P11, ref.P11) and (own.P11 > 10 * fixed.P11).all()
    assert torch.allclose(fixed.v, own.v) and (fixed.v > 0).all()


def test_centroid_noise_is_estimated_from_tracks():
    """A track moving with a gentle acceleration plus 4 mm white noise (one gap): the estimate is
    close to 4 mm, unbiased by the motion and the gap."""
    from lrn.tracklets import Track, centroid_noise
    rng = np.random.default_rng(0)
    f = np.r_[0:60, 70:130]
    t = f / 30.0
    truth = np.stack([0.2 * t + 0.25 * t ** 2, 0.01 * np.sin(t), 0 * t], 1)
    z = truth + rng.normal(0, 0.004, truth.shape)
    tr = Track("x", f, z, np.full(3, 0.03), False, np.full(len(f), 100))
    assert abs(centroid_noise([tr] * 3) - 0.004) < 0.0008


def test_bench_api_scores_a_custom_predictor():
    """The public API a lab would use: any object with name + accel runs through both suites."""
    from lrn.bench import forecast, loop_suite

    class Zero:
        name = "zero"

        def accel(self, hist, v, scene):
            return torch.zeros_like(v), None

    rows = forecast(Zero(), n_test=100, windows=2000)
    assert rows["h8"]["all"]["n"] == 2000 and rows["h30"]["all"]["p50_mm"] > 0
    loop = loop_suite(Zero(), n_test=100, n_val=60)
    assert loop["tuned_key"] == "sigma_a" and set(loop["persistence"]) == {"6", "15", "30", "60"}
    assert 0 <= loop["surprise"]["auroc_vs_landings"] <= 1


def test_harnesses_default_to_the_shipped_checkpoints_and_never_overwrite_published_results(
        tmp_path, monkeypatch):
    from lrn import model
    monkeypatch.setattr(model, "OUT", tmp_path / "out")
    paths = model.model_paths(None)                        # no trained models: the shipped ones
    assert paths and all(p.parent == model.RELEASE for p in paths)
    js, md = model.output_paths(False, "loop")             # default: the untracked scratch folder
    assert js == tmp_path / "out" / "results" / "loop.json" and md.parent == js.parent
    js, md = model.output_paths(True, "loop")              # --publish: the tracked tables
    assert js.parent == model.RESULTS and md.name == "results_loop.md"


def test_multi_body_metrics_are_consistent():
    """Every visible track-frame is correct, swapped or missed; a track owns its body at the end only
    if it held that body's observation on the body's last visible frame."""
    from lrn.multi import K_BODIES, track, visibility
    es = EpisodeSet(sim.simulate_groups(20, K_BODIES, frames=90, seed=11), CPU, noise_seed=5)
    vis = visibility(es.n, es.frames, seed=1)
    r = track(ConstantVelocity(), es, vis, K_BODIES, q_scale=1.0, sigma_a=10.0, states=True)
    assert abs(r["correct"] + r["swapped"] + r["missed"] - 1) < 1e-6
    own = torch.arange(es.n) % K_BODIES
    t = r["took"][:, 32:]
    v = vis[:, 32:]
    last = torch.where(v, torch.arange(t.shape[1])[None].expand_as(t), torch.full_like(t, -1)).amax(1)
    owned = (t[torch.arange(es.n), last] == own).float().mean().item()
    assert abs(owned - r["owned_at_end"]) < 1e-6


def test_no_observation_is_taken_twice():
    """Regression: the impulse hypothesis and recover marked the taken observations with scatter_,
    and a track that took nothing wrote False over observation 0, so two tracks could take it."""
    from lrn.multi import K_BODIES, track, visibility
    es = EpisodeSet(sim.simulate_groups(40, K_BODIES, frames=120, seed=11, kick_frac=0.5), CPU,
                    noise_seed=5)
    vis = visibility(es.n, es.frames, seed=1)
    for kw in ({"impulse": 1.0}, {"recover": True}, {"impulse": 1.0, "eliminate": True}):
        t = track(ConstantVelocity(), es, vis, K_BODIES, q_scale=1.0, sigma_a=10.0, states=True,
                  **kw)["took"][:, 32:].reshape(-1, K_BODIES, es.frames - 32)
        for b in range(K_BODIES):
            assert ((t == b).sum(1) <= 1).all(), kw


def test_gravity_is_identified_from_free_flights_only_and_causally():
    """lrn.identify: a body dropped in the simulator (bounces included) gives back its g from its own
    observed flights, to about 1 %, and no frame uses observations after it."""
    from lrn.identify import MIN_RUN, gravity_track
    es = EpisodeSet(sim.simulate(40, frames=180, seed=3), CPU, noise_seed=9)
    errs, n_ok = [], 0
    for i in range(es.n):
        g, sd = gravity_track(es.obs[i], es.scene[i])
        assert np.isnan(g[:MIN_RUN]).all()                    # never before a full flight
        g2, _ = gravity_track(es.obs[i, :100], es.scene[i])   # causal: the future does not matter
        assert np.allclose(g[:100], g2, equal_nan=True)
        ok = np.isfinite(g) & (sd < 0.05)
        if ok.any():
            n_ok += 1
            errs.append(abs(g[ok][-1] / float(es.scene[i, sim.S["g"]]) - 1))
    assert n_ok >= 15 and np.median(errs) < 0.01


def test_physics_informed_variants_have_finite_gradients():
    """Regression: the fit-residual input sqrt(mean(r^2)) had an infinite gradient once the rollout
    extends an exact parabola (r = 0), and training went NaN from the first step."""
    es = EpisodeSet(sim.simulate(64, frames=90, seed=3), CPU)
    b = es.batch(*es.sample_index(32, torch.Generator().manual_seed(0)), 30)
    for kw in ({"fit_inputs": True}, {"residual": True}):
        net = DynamicsNet(**kw)
        mean, sig = rollout(net, b.hist, b.scene, 30)
        gaussian_nll(mean, sig, b.future).backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_latent_model_runs_in_the_loop_and_round_trips(tmp_path):
    """LatentNet keeps a 64-float state per body: it trains through the loop, predicts open-loop
    through its own tracker, and loads back from a checkpoint with identical outputs."""
    from lrn.latent import LATENT, LatentNet
    from lrn.loop import Tracker, loop_nll
    from lrn.model import load
    es = EpisodeSet(sim.simulate(64, frames=120, seed=12), CPU, noise_seed=4)
    traj, t = es.sample_index(16, torch.Generator().manual_seed(0))
    net = LatentNet()
    b = es.batch(traj, t, 30)
    mean, sig = rollout(net, b.hist, b.scene, 30)
    assert mean.shape == sig.shape == (16, 30, 3) and (sig > 0).all()
    lt = t.clamp(max=es.frames - 1 - 10 - 60)
    loss = gaussian_nll(mean, sig, b.future) + loop_nll(net, es, traj, lt, torch.Generator().manual_seed(1))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    trk = Tracker(net, b.hist, b.scene)
    assert trk.h.shape == (16, LATENT)
    path = tmp_path / "latent.pt"
    torch.save({"state": net.state_dict(), "g_given": False, "width": 128, "arch": "latent"}, path)
    back = load(path, CPU)
    with torch.no_grad():
        torch.testing.assert_close(rollout(back, b.hist, b.scene, 5)[0], rollout(net, b.hist, b.scene, 5)[0])


def test_ridge_probe_recovers_a_linear_signal():
    from lrn.probe import ridge_r2
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 8, generator=g)
    Y = torch.stack([X[:, 0] * 2 + 0.01 * torch.randn(2000, generator=g), torch.randn(2000, generator=g)], 1)
    r2 = ridge_r2(X, Y, lam=1e-4)
    assert r2[0] > 0.99 and abs(r2[1]) < 0.05


def test_actions_reach_the_model_only_when_announced():
    """EpisodeSet.action_at returns the push on its frame and zero elsewhere; a LatentNet with
    actions=True produces a different prediction when the push is announced than when it is not."""
    from lrn.latent import LatentNet
    from lrn.loop import Tracker
    ep = sim.simulate(64, frames=120, seed=13, kick_frac=1.0)
    es = EpisodeSet(ep, CPU, noise_seed=6)
    i = torch.arange(es.n)
    a = es.action_at(i, es.kick_frame)
    torch.testing.assert_close(a, es.kick_dv)
    assert es.action_at(i, es.kick_frame + 1).abs().sum() == 0
    net = LatentNet(actions=True)
    torch.nn.init.normal_(net.head[-1].weight, std=0.1)     # a non-trivial head for the test
    trk1 = Tracker(net, es.obs[:, :32], es.scene)
    trk2 = Tracker(net, es.obs[:, :32], es.scene)
    with torch.no_grad():
        trk1.predict(torch.ones(es.n, 3))
        trk2.predict(None)
    assert (trk1.p - trk2.p).abs().max() > 0


def test_stereo_render_sees_only_visible_surfaces():
    """Rendered points lie on the surface they are labelled with (up to the stereo noise), a box
    hidden behind another box gets no points, and a lone box is detected with no false positives."""
    import numpy as np

    from lrn.cloud import BELT, FLOOR, StereoCamera, detect, render_frame
    rng = np.random.default_rng(0)
    cam = StereoCamera(position=(0.0, -1.0, 1.0), look_at=(0.0, 0.0, 0.0), hfov_deg=60.0,
                       width=200, height=150, sigma_disp=0.0, dropout=0.0)
    centers = np.array([[0.0, 0.0, 0.05], [0.0, 0.3, 0.02]])     # the second hides behind the first?
    half = np.array([[0.05, 0.05, 0.05], [0.01, 0.01, 0.02]])
    pts, lab, _ = render_frame([cam], centers, half, x_end=1.0, z_floor=-0.5, rng=rng)
    on_box = lab == 0
    assert on_box.sum() > 50
    assert (np.abs(pts[on_box] - centers[0]) <= half[0] + 1e-4).all()     # on the box surface
    assert np.abs(pts[lab == BELT][:, 2]).max() < 1e-4                     # belt points at z = 0
    fl = pts[lab == FLOOR]
    assert (fl[:, 0] >= 1.0 - 1e-4).all() and np.abs(fl[:, 2] + 0.5).max() < 2e-3   # past the belt end
    from lrn.cloud import CloudFrame
    ds = detect(CloudFrame(0.0, pts, lab), x_end=1.0, z_floor=-0.5)
    assert {d.truth for d in ds} <= {0, 1} and any(d.truth == 0 for d in ds)
    c = [d for d in ds if d.truth == 0][0].centroid
    assert np.linalg.norm(c - centers[0]) < 0.05                           # partial view: biased, close


def test_point_encoder_builds_trains_and_improves_on_the_centroid():
    """A few rendered scenes: the dataset has single-body clusters, the net trains, and on its own
    training data it beats the raw centroid (a smoke test of the whole measurement pipeline)."""
    from lrn import pointenc
    ep = sim.simulate_groups(6, 4, seed=5)
    data = pointenc.build(ep, 4, range(6), range(40, 180, 10), seed=0)
    assert len(data["feat"]) > 40 and data["feat"].shape[1:] == (pointenc.N_PTS, 6)
    net = pointenc.train(data, steps=300, batch=64)
    res = pointenc.score(net, data)
    assert res["learned_err_p50_mm"] < res["centroid_err_p50_mm"]


def test_attention_attributes_points_and_tracks_several_bodies():
    """Attention attribution end to end on two short scenes: the net trains to beat "nobody" on
    every point, the oracle pipeline keeps every identity, and a track birth resets a slot."""
    from lrn import attend
    from lrn.pointenc import PointObsNet
    from lrn.predict import T
    ep = sim.simulate_groups(2, 4, frames=T + 12, seed=5)
    fg = attend.render_foreground(ep, range(2), range(T, T + 12), seed=0)
    att = attend.train(fg, ep, steps=150, batch=16)
    pred = ConstantVelocity()
    torch.set_grad_enabled(False)
    try:
        rec = attend.track_scenes("oracle", ep, fg, 2, pred, PointObsNet().eval(), None)
        r = attend.score(rec, ep, fg)
        assert r["correct"] == 1.0 and r["swapped"] == 0.0
        rec = attend.track_scenes("attention", ep, fg, 2, pred, PointObsNet().eval(), att)
        assert rec["took"].shape == (2 * (attend.K + attend.BORN), T + 12)
    finally:
        torch.set_grad_enabled(True)


def test_take_format_round_trip_and_tracking(tmp_path):
    """A simulated scene exported as a movendi-cloudtake-1 take reads back, and the take pipeline
    finds the body where the simulator put it and tracks it."""
    from lrn import take
    ep = sim.simulate_groups(1, 1, frames=90, seed=3)
    path = take.export_sim(ep, 0, tmp_path / "rec", k=1, frames=range(30, 90))
    tk = take.Take(path)
    assert len(tk) == 60 and abs(tk.fps - 60) < 0.1
    meas = take.measure(tk, "labels")
    seen = meas["seen"]
    assert seen.mean() > 0.5
    truth = ep.pos[0, 30:90] * np.array([-1, -1, 1])                  # the take's frame
    err = np.linalg.norm(tk.from_model(meas["centroid"][seen]) - truth[seen], axis=1)
    assert np.median(err) < 0.03
    rows = take.evaluate(tk, meas, x_end=float(ep.scene[0, S["x_end"]]))
    assert {r["process_model"] for r in rows} == {"constant velocity", "v2.1", "v3"}


def test_take_loop_at_30_fps_matches_60_fps():
    """A sensor slower than the model's 60 Hz: every model step between two frames must go through
    the loop's persist update. Skipping it once put v2.1 into a vertical limit cycle."""
    from lrn import take
    from lrn.model import CHECKPOINTS, load
    torch.set_grad_enabled(False)
    try:
        ep = sim.simulate(200, frames=180, seed=11)
        i = next(j for j in range(200) if ep.contact[j, 30:].all() and ep.pos[j, 30:, 0].max()
                 < ep.scene[j, S["x_end"]])
        net = load(CHECKPOINTS / "v3_s0.pt", CPU)
        sc = take.scene_vector(ep.scene[i, [S["hx"], S["hy"], S["hz"]]], float(ep.scene[i, S["x_end"]]),
                               float(ep.scene[i, S["z_floor"]]))
        errs = {}
        for step in (1, 2):
            z = ep.pos[i, 30::step].astype(np.float32)
            r = take.track(z, np.full_like(z, 1e-6), np.ones(len(z), bool), net, {"q_scale": 2.0}, sc, step)
            errs[step] = r["forecast_0.5s_p50_mm"]
        assert errs[2] < 10 and errs[2] < 3 * errs[1] + 2
    finally:
        torch.set_grad_enabled(True)


def _one_body(shape: float, vb: float = 0.5, crr: float = 0.0) -> np.ndarray:
    sc = np.zeros((1, len(S)))
    sc[:, S["x_end"]], sc[:, S["z_floor"]] = 10.0, -1.0
    sc[:, [S["hx"], S["hy"], S["hz"]]] = 0.03
    sc[:, S["g"]], sc[:, S["vb"]], sc[:, S["mu"]], sc[:, S["e"]] = 9.81, vb, 0.5, 0.3
    sc[:, S["shape"]], sc[:, S["crr"]] = shape, crr
    return sc


def test_world_v1_rolling_sphere_and_spinning_box():
    """A solid sphere set down at rest on a moving belt rolls away at 2/7 of the belt speed (the
    textbook result), rolling resistance then brings it to the belt's speed, and a box's spin dies
    under friction torque. World v0 has no rotation at all."""
    sc = _one_body(1.0)
    p, v, w, yaw = np.array([[0.0, 0.0, 0.03]]), np.zeros((1, 3)), np.zeros((1, 3)), np.zeros(1)
    for _ in range(240):
        sim.step(p, v, sc, DT / sim.SUBSTEPS, w, yaw)
    assert abs(v[0, 0] - 2 / 7 * 0.5) < 1e-3 and abs(w[0, 1] - (v[0, 0] - 0.5) / 0.03) < 1e-2
    sc[:, S["crr"]] = 0.02
    for _ in range(240 * 4):
        sim.step(p, v, sc, DT / sim.SUBSTEPS, w, yaw)
    assert abs(v[0, 0] - 0.5) < 1e-3
    sc = _one_body(0.0)
    p, v, w = np.array([[0.0, 0.0, 0.03]]), np.array([[0.5, 0.0, 0.0]]), np.array([[0.0, 0.0, 5.0]])
    for _ in range(40):
        sim.step(p, v, sc, DT / sim.SUBSTEPS, w, yaw)
    assert w[0, 2] == 0.0 and yaw[0] != 0.0
    e0, e1 = sim.simulate(50, seed=4), sim.simulate(50, seed=4, world="v1")
    assert e0.yaw is None and (e0.scene[:, S["shape"]] == 0).all()
    assert e1.yaw.shape == (50, 180) and 0 < (e1.scene[:, S["shape"]] == 1).mean() < 1
    assert np.isfinite(e1.pos).all()


def test_render_spheres_and_turned_boxes():
    from lrn.cloud import default_rig, render_frame
    c = np.array([[0.2, -0.1, 0.03], [0.5, 0.1, 0.03]])
    half = np.array([[0.03, 0.03, 0.03], [0.04, 0.015, 0.03]])
    pts, lab, _ = render_frame(default_rig(), c, half, 1.2, -0.5, np.random.default_rng(0),
                               yaw=np.array([0.0, 0.7]), shape=np.array([1, 0]))
    r = np.linalg.norm(pts[lab == 0] - c[0], axis=1)
    assert (lab == 0).sum() > 30 and abs(np.median(r) - 0.03) < 0.004
    q = pts[lab == 1] - c[1]
    rot = np.array([[np.cos(0.7), np.sin(0.7)], [-np.sin(0.7), np.cos(0.7)]])
    local = q[:, :2] @ rot.T                                     # into the box's own frame
    assert np.percentile(np.abs(local[:, 1]), 95) < 0.015 + 0.01


def test_object_net_and_world_v1_model_run():
    from lrn import objects
    from lrn.cloud import default_rig
    from lrn.latent import LatentNet
    from lrn.loop import Tracker
    ep = sim.simulate_groups(3, 4, frames=60, seed=5, world="v1")
    d = objects.build(ep, 4, range(3), range(30, 60, 10), 0, [default_rig()])
    assert len(d["feat"]) > 10 and set(d["sphere"].unique().tolist()) <= {0.0, 1.0}
    net = objects.train(d, steps=30, batch=32)
    assert objects.score(net, d)["n"] == len(d["feat"])
    lat = LatentNet(world_v1=True)
    es = EpisodeSet(ep, CPU, noise_seed=0)
    with torch.no_grad():
        trk = Tracker(lat, es.obs[:, :32], es.scene)
        trk.predict()
    assert torch.isfinite(trk.p).all()


def test_self_supervised_objective_uses_observations_only(tmp_path, monkeypatch):
    """Observation sequences from a simulation (30 fps) and from a measured take: interpolated
    between observed frames, and the self-supervised fine-tune runs on them without any truth."""
    from lrn import model, selfsup
    ep = sim.simulate(12, frames=180, seed=6)
    d = selfsup.from_sim(ep, every=2)
    assert d.seen.float().mean() == 0.5 and d.every == 2
    assert (d.z[:, 1:-1:2] - (d.z[:, 0:-2:2] + d.z[:, 2::2]) / 2).abs().max() < 1e-5   # linear fill
    monkeypatch.setattr(selfsup, "OUT", tmp_path)
    net, path = selfsup.fine_tune(str(model.V21), d, steps=3, batch=8)
    assert path.exists()
    meas = {"seen": np.array([False, True, True, False, True]),
            "centroid": np.arange(15, dtype=np.float32).reshape(5, 3)}
    s = selfsup.from_take(meas, torch.zeros(len(S)), fps=30.0)
    assert s.z.shape == (1, 7, 3) and s.seen[0].tolist() == [True, False, True, False, False, False, True]


def test_guide_rails_bounce_bodies_back():
    """World v1's guide rails: a sphere rolling sideways into a rail comes back with the
    restitution; above the rails' top, or with no rails, it passes."""
    sc = _one_body(1.0, vb=0.0)
    sc[:, S["rail_w"]], sc[:, S["rail_h"]] = 0.1, 0.05
    p, v, w, yaw = np.array([[0.0, 0.05, 0.03]]), np.array([[0.0, 0.5, 0.0]]), np.zeros((1, 3)), np.zeros(1)
    w[0, 0] = -0.5 / 0.03                                      # rolling sideways
    for _ in range(120):
        sim.step(p, v, sc, DT / sim.SUBSTEPS, w, yaw)
        assert p[0, 1] + 0.03 <= 0.1 + 1e-9
    assert v[0, 1] < 0
    sc[:, S["rail_w"]] = 0.0
    p, v = np.array([[0.0, 0.05, 0.03]]), np.array([[0.0, 0.5, 0.0]])
    for _ in range(120):
        sim.step(p, v, sc, DT / sim.SUBSTEPS, w, yaw)
    assert p[0, 1] > 0.1


def test_motion_state_labels():
    """Truth states: a body resting on a stopped belt is static, one riding a moving belt is carried,
    a sphere rolling relative to it is moving, and a dropped body is airborne until it lands."""
    from lrn import states
    ep = sim.simulate(400, frames=120, seed=8, world="v1")
    st = states.truth_states(ep)
    assert st.shape == (400, 120) and set(st.unique().tolist()) == {0, 1, 2, 3}
    air = ~torch.from_numpy(ep.contact)
    assert (st[air] == states.STATES.index("airborne")).all()


def test_take_measures_its_channel_from_the_rails(tmp_path):
    """A world-v1 scene with guide rails, exported as a take without its "belt" entry: the channel
    (rails' inner faces, their height) is measured from the structure standing beside the belt."""
    import json

    from lrn import take
    ep = sim.simulate_groups(40, 1, frames=40, seed=4, world="v1")
    g = next(i for i in range(40) if ep.scene[i, S["rail_w"]] > 0)
    path = take.export_sim(ep, g, tmp_path / "rec", k=1, frames=range(30, 34))
    idx = json.loads((path / "index.json").read_text())
    rw, rh = idx["belt"]["half_width"], idx["belt"]["rail_h"]
    del idx["belt"]
    (path / "index.json").write_text(json.dumps(idx))
    tk = take.Take(path)
    assert abs(tk.belt_y0) < 0.01 and abs(tk.belt_half - rw) < 0.01 and abs(tk.rail_h - rh) < 0.02


def test_gate_table_splits_world_v1_by_shape():
    from lrn.gate import results_md
    m = {f"h{h}": {"all": {"p50_mm": 1.0, "p90_mm": 2.0, "n": 5}} for h in (8, 30)}
    row = {"name": "x", "metrics": m, "by_shape": {"sphere": m, "box": m},
           "resources": {"params": 1, "us_per_call_b1": 1.0, "us_per_body_b1024": 1.0}}
    md = results_md({"date": "d", "git": "g", "device": "cpu", "n_traj": 1, "n_windows": 1,
                     "world": "v1", "rows": [row]})
    assert "results/gate_v1.json" in md and "By shape" in md and "| x | 1.0 / 2.0" in md


def test_tracklets_from_a_take_with_several_objects(tmp_path):
    """A simulated scene with several bodies, exported as a take: the extractor links each moving
    body into its own track, turned to move toward +x, and the fixed split holds out every third take."""
    from lrn import take, tracklets
    ep = sim.simulate_groups(30, 3, frames=180, seed=9)
    g = max(range(30), key=lambda i: np.ptp(ep.pos[3 * i:3 * i + 3, 60:, 0], axis=1).min())
    path = take.export_sim(ep, g, tmp_path / "rec", k=3, frames=range(60, 180, 2))
    trs = tracklets.extract(take.Take(path), "rec")
    assert len(trs) >= 2
    for t in trs:
        assert t.z[-1, 0] > t.z[0, 0] and len(t.frames) >= tracklets.MIN_FRAMES
    tr, te = tracklets.split([f"t{i:02d}" for i in range(9)])
    assert te == ["t02", "t05", "t08"] and len(tr) == 6


def test_view_linking_bridges_a_gap_and_predicts_every_frame(tmp_path, monkeypatch):
    """Objects unseen for 10 frames (as when a cluster merges): the benchmark linking ends their
    tracks, the view linking keeps each one, and follow() predicts every frame across the gap."""
    from lrn import take, tracklets
    from lrn.model import CHECKPOINTS, load
    ep = sim.simulate_groups(30, 3, frames=180, seed=9)
    g = max(range(30), key=lambda i: np.ptp(ep.pos[3 * i:3 * i + 3, 60:, 0], axis=1).min())
    tk = take.Take(take.export_sim(ep, g, tmp_path / "rec", k=3, frames=range(60, 180, 2)))
    frame = take.Take.frame

    def hidden(self, i):
        fr = frame(self, i)
        if 25 <= i < 35:
            fr.label = np.zeros_like(fr.label)
        return fr
    monkeypatch.setattr(take.Take, "frame", hidden)
    across = lambda trs: [t for t in trs if t.frames[0] < 25 and t.frames[-1] >= 35]      # noqa: E731
    assert not across(tracklets.extract(tk, "rec"))
    kept = across(tracklets.extract(tk, "rec", link=tracklets.VIEW))
    assert len(kept) >= 2
    run = tracklets.follow(kept[0], tk, load(CHECKPOINTS / "v3_s0.pt", torch.device("cpu")))
    span = range(int(kept[0].frames[0]) + 1, int(kept[0].frames[-1]) + 1)
    assert all(f in run["belief"] for f in span) and not any(run["observed"][f] for f in range(25, 35))


def test_matched_benchmark_and_sensor():
    """The protocol-matched synthetic set: spheres between rails on the belt, 30 fps; constant
    velocity's 0.5 s errors against the observations are finite and a few mm to cm. The matched
    sensor's observations drift slowly (their error is correlated from frame to frame) and the loop
    sees every other frame."""
    from lrn import sim2real
    from lrn.tracklets import noise_kw
    d = sim2real.matched_set(400, seed=3)
    assert len(d["obs"]) > 10 and d["obs"].shape[1] == 60
    assert (d["scene"][:, sim.S["shape"]] == 1).all() and (d["scene"][:, sim.S["rail_w"]] > 0).all()
    e = sim2real.matched_errors(ConstantVelocity(), d, noise_kw("sigma_a", 3.0))
    assert 0.002 < np.nanmedian(e) < 0.05
    es = EpisodeSet(sim.simulate(50, seed=4, world="v1"), CPU, sensor="matched")
    err = (es.obs - es.pos).numpy()
    lag = np.corrcoef(err[:, 1:, 0].ravel(), err[:, :-1, 0].ravel())[0, 1]
    assert es.every == 2 and lag > 0.9


def test_reality_effects_and_zero_strength():
    """E1's reality: at strength 0 every hidden effect vanishes (complexity 3 gives exactly the
    installation's world v1, complexity 0); at the reference strength the belt surges and stalls,
    out-of-round spheres wander sideways more, and a held object stays still while the belt moves."""
    from lrn import reality
    base = reality.simulate(200, 0, session=1, seed=3)
    none = reality.simulate(200, 3, session=1, seed=3, strength=0.0)
    assert np.array_equal(base.pos, none.pos)
    assert (base.scene[:, sim.S["vb"]] == base.scene[0, sim.S["vb"]]).all()     # one installation
    c1 = reality.simulate(200, 1, session=1, seed=3)
    assert c1.extras["belt_speed"].std() > 0.05 * c1.extras["belt_speed"].mean()
    c2 = reality.simulate(200, 2, session=1, seed=3)
    lat = lambda ep: np.median(np.abs(np.diff(ep.pos[:, :, 1], axis=1)).sum(1))   # noqa: E731
    assert lat(c2) > 1.2 * lat(c1)
    c3 = reality.simulate(400, 3, session=1, seed=3)
    held = c3.extras["held"]
    i, f = np.argwhere(held[:, 1:] & held[:, :-1])[0]
    assert np.allclose(c3.pos[i, f + 1, :2], c3.pos[i, f, :2])


def test_e1_observation_and_evaluation():
    """E1: reality seen by the rig (30 fps, drift) gives self-supervised sequences observed every other
    60 Hz frame, and the twin's evaluation returns truth errors for both test sets."""
    from lrn import e1, reality
    from lrn.model import load
    ep = e1.concat([reality.simulate(40, 3, s, seed=s, strength=1.0) for s in (0, 1)])
    d = e1.observe(ep, seed=0)
    assert (d["obs"].shape == (80, 90, 3) and d["seqs"].seen[:, ::2].all()
            and not d["seqs"].seen[:, 1::2].any())
    assert (d["scene"][:, sim.S["g"]] == 0).all()                   # the physics stays hidden
    sets = {"val": d, "same system": d, "new system": d}
    r = e1.evaluate(load("checkpoints/v3/v3_s0.pt", CPU), sets)
    assert r["q_scale"] in e1.Q_GRID and 0 < r["same system"]["truth_p50_mm"] < 200


def test_rig_params_from_the_templates(tmp_path):
    """The drop and tilt tests' analysis: tan of the angles, the square root of the height ratio, the
    speed ratio, and the model's command line."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rig_params", "scripts/rig_params.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    (tmp_path / "belt_speed.csv").write_text("distance_m,time_s\n1.0,5.0\n1.0,5.0\n")
    (tmp_path / "drops.csv").write_text("ball,drop_m,rebound_m,sideways\nB1,0.2,0.05,no\nB2,0.2,0.05,no\n")
    (tmp_path / "rail_impacts.csv").write_text("ball,speed_in_mps,speed_out_mps\nB1,0.4,0.1\nB2,-0.2,0.05\n")
    (tmp_path / "tilt_rolling.csv").write_text("ball,orientation,angle_deg\nB1,1,1.0\n")
    (tmp_path / "tilt_sliding.csv").write_text("ball,spot,angle_start_deg,angle_slide_deg\nB1,1,25,20\n")
    est = rp.estimate(tmp_path)
    assert abs(est["vb"][0] - 0.2) < 1e-9 and abs(est["e_belt_0.2m"][0] - 0.5) < 1e-9
    assert abs(est["e"][0] - 0.25) < 1e-9
    assert (abs(est["crr"][0] - np.tan(np.radians(1.0))) < 1e-9
            and abs(est["mu"][0] - np.tan(np.radians(20))) < 1e-9)


class _Contacts:
    """A process model for the contact-layer tests: a fixed acceleration, and E5's contact layer with
    fixed parameters (restitution e for both contacts, no offsets)."""
    contacts = True

    def __init__(self, a, e=0.5, rest=False):
        self.a, self.e, self.contact_rest = torch.tensor(a), e, rest

    def accel(self, hist, v, scene):
        return self.a.expand_as(v).clone(), torch.full_like(v, 1.0)

    def contact_params(self, scene):
        e, z = torch.full_like(scene[:, 0], self.e), torch.zeros_like(scene[:, 0])
        return e, e, z, z


def _contact_scene(r=0.03, rail_w=0.1, rail_h=0.05):
    sc = torch.zeros(1, len(S))
    sc[0, S["x_end"]], sc[0, S["z_floor"]] = 1.5, -0.5
    sc[0, S["hx"]] = sc[0, S["hy"]] = sc[0, S["hz"]] = r
    sc[0, S["shape"]], sc[0, S["rail_w"]], sc[0, S["rail_h"]] = 1.0, rail_w, rail_h
    return sc


def _start(trk, p, v):
    trk.p, trk.v = torch.tensor([p]), torch.tensor([v])


def test_contact_layer_reflects_off_a_rail():
    """E5: a sphere whose predicted side crosses a guide rail is put back inside the channel, its
    sideways velocity reversed and scaled by the restitution; the velocity's covariance follows the
    reflection and gains the impulse's uncertainty."""
    from lrn.loop import CONTACT_SIGMA_E, Tracker
    from lrn.predict import T
    trk = Tracker(_Contacts([0.0, 0.0, 0.0], e=0.5), torch.zeros(1, T, 3), _contact_scene())
    _start(trk, [0.0, 0.069, 0.03], [0.0, 0.5, 0.0])          # 1 mm from the rail, moving toward it
    P11 = (trk.P11 + (trk.sigma_a * trk.q_scale) ** 2 * DT * DT)[0, 1]
    trk.predict()
    assert trk.p[0, 1] + 0.03 <= 0.1 and abs(trk.v[0, 1] + 0.25) < 1e-6
    assert torch.isclose(trk.P11[0, 1], 0.25 * P11 + (CONTACT_SIGMA_E * 0.5) ** 2)
    _start(trk, [0.0, 0.0, 0.03], [0.0, 0.5, 0.0])             # far from the rail: untouched
    trk.predict()
    assert abs(trk.v[0, 1] - 0.5) < 1e-6


def test_contact_layer_lets_a_resting_ball_rest():
    """E5b's fix: under gravity, a ball resting on the belt stays on it with no vertical velocity and
    no impulse uncertainty, step after step. Without the resting threshold (E5 as first built) it
    bounces off the belt at every step: the failure that made E5's hybrid fragile at 30 fps."""
    from lrn.loop import Tracker
    from lrn.predict import T
    trk = Tracker(_Contacts([0.0, 0.0, -9.81], e=0.5, rest=True), torch.zeros(1, T, 3), _contact_scene())
    _start(trk, [0.0, 0.0, 0.03], [0.0, 0.0, 0.0])
    ref = Tracker(ConstantVelocity(), torch.zeros(1, T, 3), _contact_scene(), sigma_a=1.0)
    _start(ref, [0.0, 0.0, 0.03], [0.0, 0.0, 0.0])
    ref.P11 = trk.P11.clone()
    for _ in range(60):
        trk.predict()
        ref.predict()
        assert abs(trk.p[0, 2] - 0.03) < 1e-6 and trk.v[0, 2] == 0.0
    assert torch.allclose(trk.P11, ref.P11)                       # only the process noise
    trk.pred.contact_rest = False
    _start(trk, [0.0, 0.0, 0.03], [0.0, 0.0, 0.0])
    vz = []
    for _ in range(60):
        trk.predict()
        vz.append(float(trk.v[0, 2]))
    assert max(vz) > 0.05                                         # it chatters


def test_contact_parameters_get_gradients():
    """E5's identification trains only the contact parameters (two restitutions, two offsets) by the
    observation likelihood: each must receive a finite, non-zero gradient through the loop (the
    contact layer once broke autograd with an in-place edit)."""
    from lrn.model import CHECKPOINTS, load
    from lrn.selfsup import from_sim, loop_obs_nll
    net = load(CHECKPOINTS / "v3_s0.pt", CPU)
    net.contacts, net.contact_rest = True, True
    for p in net.parameters():
        p.requires_grad_(False)
    object.__setattr__(net, "e_table", torch.nn.Parameter(torch.tensor([[-0.8, -0.8, 1.0, 0.5]])))
    d = from_sim(sim.simulate(64, seed=3, world="v1"), noise=0.003, every=2)
    loop_obs_nll(net, d, torch.arange(32), torch.full((32,), 40)).backward()
    g = net.e_table.grad[0]
    assert torch.isfinite(g).all() and (g != 0).all(), g


def test_docs_links_and_paths_resolve():
    """Every relative link in the Markdown docs, and every repository path quoted in backticks
    (`lrn/...`, `docs/...`, ...), points to a file that exists."""
    import re
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    files = subprocess.check_output(["git", "ls-files", "*.md"], cwd=root, text=True).split()
    missing = []
    for f in files:
        here = (root / f).parent
        text = (root / f).read_text()
        for t in re.findall(r"\]\(([^)\s]+)\)", text):
            t = t.split("#")[0]
            if t and not t.startswith(("http", "mailto:")) and not (here / t).exists():
                missing.append(f"{f}: {t}")
        quoted = r"`((?:lrn|docs|scripts|tests|examples|results|checkpoints)/[^`\s*<>{}]+)`"
        for t in re.findall(quoted, text):
            t = t.split("::")[0].rstrip(".,;:")                 # a pytest node id names its file
            if not (root / t).exists() and not (here / t).exists():
                missing.append(f"{f}: `{t}`")
    assert not missing, missing


def _track(frames, z, extent=(0.03, 0.03, 0.03), take="t"):
    from lrn.tracklets import Track
    frames = np.asarray(frames)
    return Track(take, frames, np.asarray(z, np.float32), np.asarray(extent), False, np.full(len(frames), 50))


def test_forecast_windows_align_with_the_scored_forecasts():
    """E5's window labels are matched to the real benchmark's forecast errors by position: the forecast
    start frames (lrn.e5.starts) must be exactly the frames lrn.take.track scores from, gaps included."""
    from lrn.e5 import starts
    from lrn.tracklets import noise_kw, track_errors
    frames = np.r_[0:40, 44:70, 71:90]                                    # two gaps
    z = np.stack([0.15 * frames / 30, np.zeros(len(frames)), np.full(len(frames), 0.03)], 1)
    tr = _track(frames, z)
    errs = track_errors([tr], {"t": 100}, ConstantVelocity(), noise_kw("sigma_a", 1.0), 1.0, 0.1, 0.05, 30.0)
    s = starts(frames)
    assert len(errs[0]) == len(s) > 0
    assert all(f in set(frames.tolist()) and f + 15 in set(frames.tolist()) for f in s)


def test_window_labels_find_rail_contacts_and_abrupt_changes():
    """E5's labels from the observations: a ball that rolls along the middle of the belt is free; one
    that bounces off a rail is a rail contact and abrupt; one that drops onto the belt is vertical."""
    from lrn.e5 import labels
    f = np.arange(90)
    t = f / 30
    free = _track(f, np.stack([0.2 * t, np.zeros(90), np.full(90, 0.03)], 1))
    y = np.where(t < 0.5, 0.07 - 0.25 * (0.5 - t), 0.07 - 0.08 * (t - 0.5))   # into the rail, e about 0.3
    bounce = _track(f[:60], np.stack([0.2 * t, y, np.full(90, 0.03)], 1)[:60])
    # held 7 cm up, then let go
    zdrop = np.where(t < 0.5, 0.10, np.maximum(0.03, 0.10 - 0.5 * 9.81 * (t - 0.5) ** 2))
    drop = _track(f, np.stack([0.2 * t, np.zeros(90), zdrop], 1))
    lf, lb, ld = (labels(x, 0.1, 30.0) for x in (free, bounce, drop))
    assert not any(v["contact"] or v["abrupt"] for v in lf.values())
    assert any(v["rail"] and v["abrupt"] for v in lb.values())
    assert any(v["vertical"] for v in ld.values()) and not any(v["rail"] for v in ld.values())


def test_contact_offsets_from_the_training_tracks():
    """E5's starting offsets: the support offset is the tracks' resting height above their radius; the
    rail offset is how far the tracks come past the measured rail (zero if they never do)."""
    from lrn.e5 import offsets_from_tracks
    f = np.arange(30)
    rest = [_track(f, np.stack([0.01 * f, np.full(30, y), np.full(30, 0.035)], 1))
            for y in (0.0, 0.075, -0.08)]
    rail, sup = offsets_from_tracks(rest, 0.1)
    assert abs(sup - 0.005) < 1e-6 and abs(rail - 0.0075) < 1e-6        # median of 5 mm and 10 mm past
    rail, _ = offsets_from_tracks(rest[:1], 0.1)
    assert rail == 0.0


def test_e4_verdicts_read_the_intervals():
    """E4's four predictions from the paired intervals (negative: better than the reference)."""
    from lrn.e4 import verdicts
    ci = lambda lo, hi: {"p50_diff_ci_mm": [lo, hi]}                                       # noqa: E731
    rows = {"v3": {"vs_constant_velocity": ci(-3.0, -1.0)},
            "self-trained s0": {"vs_v3": ci(-1.0, 2.0)}, "self-trained s1": {"vs_v3": ci(-4.0, -0.5)},
            "data-anchored s0": {"vs_v3": ci(-2.0, 1.0)},
            "physics-given s0": {"vs_v3": ci(0.5, 3.0)}}
    v = verdicts({"rows": rows})
    assert list(v.values()) == [True, False, True, False]



def test_e4_belt_speed_is_the_median_track_speed():
    """E4's belt speed, estimated from a day's tracks: the median over tracks of each track's median
    forward speed, gaps in a track accounted for."""
    from lrn.e4 import belt_speed
    f = np.r_[0:20, 25:40]
    tracks = [_track(f, np.stack([v * f / 30, np.zeros(len(f)), np.full(len(f), 0.03)], 1))
              for v in (0.15, 0.17, 0.30)]
    assert abs(belt_speed(tracks, 30.0) - 0.17) < 1e-6


def test_identified_contact_table_round_trips(tmp_path, monkeypatch):
    """E5's identification (fine_tune mode "contact"): only the per-installation contact table is
    trained, every weight stays frozen, and the saved checkpoint loads with the table and the contact
    layer switched on."""
    from lrn import model, selfsup
    from lrn.e5 import with_contacts
    monkeypatch.setattr(selfsup, "OUT", tmp_path)
    src = with_contacts(model.CHECKPOINTS / "v3_s0.pt", tmp_path / "v3c.pt")
    d = selfsup.from_sim(sim.simulate(16, frames=180, seed=4, world="v1"), every=2)
    d.group = torch.zeros(len(d), dtype=torch.long)
    net, path = selfsup.fine_tune(str(src), d, steps=3, batch=8, lr=0.1, mode="contact")
    start = model.load(src, CPU).state_dict()
    assert all(torch.equal(v, start[k]) for k, v in net.state_dict().items())        # weights frozen
    back = model.load(path, CPU)
    assert back.contacts and torch.equal(back.e_table, net.e_table.detach())
    assert not torch.equal(back.e_table, torch.tensor([[selfsup.E_LOGIT_DEFAULT] * 2 + [0.0, 0.0]]))


def test_version_is_the_same_everywhere():
    """The package version is written in three places; they must agree."""
    import re
    import tomllib
    from pathlib import Path

    import lrn
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    cff = re.search(r'^version: "([^"]+)"', (root / "CITATION.cff").read_text(), re.M).group(1)
    assert lrn.__version__ == project == cff


def test_published_tables_regenerate_from_the_published_results(tmp_path):
    """docs/results*.md are generated, never edited by hand: each table below is rebuilt from its
    results/*.json by the harness's own report code and must match the published one exactly."""
    import json
    from pathlib import Path

    from lrn import e1, e2, e2c, e3, e4, gate, hypotheses, loop, multi, sim2real, tracklets
    root = Path(__file__).resolve().parent.parent
    res = lambda n: json.loads((root / "results" / n).read_text())                          # noqa: E731
    text = {"results.md": gate.results_md(res("gate.json")),
            "results_gate_v1.md": gate.results_md(res("gate_v1.json")),
            "results_loop.md": loop.results_md(res("loop.json")),
            "results_loop_v1.md": loop.results_md(res("loop_v1.json")),
            "results_multi.md": multi.results_md(res("multi.json")),
            "results_hypotheses.md": hypotheses.results_md(res("hypotheses.json"))}
    for name in ("real_takes", "real_takes_cotrain", "real_takes_filter_noise", "real_takes_obs_noise"):
        text[f"results_{name}.md"] = tracklets.results_md(res(f"{name}.json"))
    reports = [("results_e1.md", lambda md: e1.report(res("e1.json"), md, None)),
               ("results_e2.md", lambda md: e2.report(res("e2.json"), md, fixed=False)),
               ("results_e2_fixed.md", lambda md: e2.report(res("e2f.json"), md, fixed=True)),
               ("results_e2c.md", lambda md: e2c.report(res("e2c.json"), md, res("e1.json")["rows"],
                                                        res("e2f.json")["rows"])),
               ("results_e3.md", lambda md: e3.report(res("e3.json"), md, None)),
               ("results_e4_balls.md", lambda md: e4.report(res("e4_balls.json"), md)),
               ("results_e4_eggs.md", lambda md: e4.report(res("e4_eggs.json"), md)),
               ("results_sim2real.md",
                lambda md: sim2real.report(res("sim2real.json"), md, None))]
    for name, make in reports:
        make(tmp_path / name)
        text[name] = (tmp_path / name).read_text()
    stale = [n for n, t in text.items() if t != (root / "docs" / n).read_text()]
    assert not stale, stale


def test_more_published_tables_regenerate_from_the_published_results():
    """The same for the harnesses whose table is built by a `results_md(rep)` of their own."""
    import json
    from pathlib import Path

    from lrn import actions, attend, objects, pointenc, probe, selfsup, states
    root = Path(__file__).resolve().parent.parent
    res = lambda n: json.loads((root / "results" / n).read_text())                          # noqa: E731
    text = {"results_probe.md": probe.results_md(res("probe.json")),
            "results_probe_v2.1.md": probe.results_md(res("probe_v2.1.json")),
            "results_probe_v3.md": probe.results_md(res("probe_v3.json")),
            "results_actions.md": actions.results_md(res("actions.json")),
            "results_states.md": states.results_md(res("states.json")),
            "results_states_v1.md": states.results_md(res("states_v1.json")),
            "results_pointenc.md": pointenc.results_md(res("pointenc.json")),
            "results_objects.md": objects.results_md(res("objects.json")),
            "results_attend.md": attend.results_md(res("attend.json")),
            "results_attend_v1.md": attend.results_md(res("attend_v1.json")),
            "results_selfsup.md": selfsup.results_md(res("selfsup.json")),
            "results_selfsup_s1.md": selfsup.results_md(res("selfsup_s1.json"))}
    stale = [n for n, t in text.items() if t != (root / "docs" / n).read_text()]
    assert not stale, stale


def test_experiment_tables_regenerate_from_the_published_results(tmp_path, monkeypatch, capsys):
    """E1b's, E5's and E5b's published tables are rebuilt from results/*.json by their own report code
    (E5's report reads its results directory, here a copy of the published files)."""
    import json
    import shutil
    from pathlib import Path

    from lrn import e1, e5
    root = Path(__file__).resolve().parent.parent
    e1.e1b_report(json.loads((root / "results" / "e1b.json").read_text()), tmp_path / "results_e1b.md", None)
    for f in ("e5_sim", "e5b_sim", "e5_balls", "e5_eggs", "e5b_balls", "e5b_eggs"):
        shutil.copy(root / "results" / f"{f}.json", tmp_path / f"{f}.json")
    monkeypatch.setattr(e5, "RESULTS", tmp_path)
    for v in ("e5", "e5b"):
        e5.report(False, v)
    capsys.readouterr()
    names = ("results_e1b.md", "results_e5.md", "results_e5b.md")
    stale = [n for n in names if (tmp_path / n).read_text() != (root / "docs" / n).read_text()]
    assert not stale, stale


def test_paired_bootstrap_matches_concatenating_each_resample():
    """The bootstrap computes each resample's median and 90th percentile from sorted pools and repeat
    counts; it must give exactly what concatenating every resample gives (empty tracks and ties
    included)."""
    from lrn.tracklets import paired_bootstrap
    rng = np.random.default_rng(1)
    a = [np.round(rng.gamma(2, 0.01, rng.integers(0, 30)), 3) for _ in range(25)]
    b = [np.round(x * rng.uniform(0.7, 1.2), 3) for x in a]

    def naive(a, b, n=300, seed=0):
        r = np.random.default_rng(seed)
        keep = [k for k in range(len(a)) if len(a[k]) and len(b[k])]
        d50, d90 = [], []
        for _ in range(n):
            idx = r.choice(keep, len(keep))
            ea, eb = np.concatenate([a[k] for k in idx]), np.concatenate([b[k] for k in idx])
            d50.append((np.median(eb) - np.median(ea)) * 1e3)
            d90.append((np.quantile(eb, 0.9) - np.quantile(ea, 0.9)) * 1e3)
        q = lambda d: [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]      # noqa: E731
        return {"p50_diff_ci_mm": q(d50), "p90_diff_ci_mm": q(d90)}
    assert paired_bootstrap(a, b, n=300) == naive(a, b)


def test_published_files_hold_no_local_paths():
    """Nothing published (results, docs, checkpoints' metadata, code) records a path on someone's machine."""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    hits = subprocess.run(["git", "grep", "-lIE", r"(/Users/|/home/)[A-Za-z]", "--", "results", "docs", "lrn",
                           "scripts", "examples", "checkpoints", "README.md"],
                          cwd=root, capture_output=True, text=True).stdout.split()
    assert not hits, hits


def test_examples_run():
    """The examples in examples/ run to the end (they are the first code a newcomer runs)."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for ex in sorted((root / "examples").glob("*.py")):
        r = subprocess.run([sys.executable, str(ex)], cwd=root, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, (ex.name, r.stderr[-2000:])


def test_take_selection_by_colour_size_and_travel():
    """scripts/select_takes.py, which fixed E4's and E5's data: brown and small is an egg, green is a
    ball, too few frames, too little travel or too big is neither, and the 25 Sep ball takes stay out."""
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "select_takes.py"
    spec = importlib.util.spec_from_file_location("select_takes", path)
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    row = lambda take, rgb, ext=(6.0, 5.0, 5.0), frames=120, travel=0.4: {          # noqa: E731
        "take": take, "rgb_median": rgb, "extent_cm": list(ext), "object_frames": frames,
        "travel_x_m": travel}
    brown, green = [150, 100, 60], [80, 160, 70]
    rows = [row("rec-20260916-1", brown), row("rec-20260922-1", green, (8.0, 7.0, 7.0)),
            row("rec-20260916-2", brown, frames=60), row("rec-20260916-3", brown, travel=0.1),
            row("rec-20260916-4", brown, (9.0, 5.0, 5.0)), row("rec-20260925-1", green, (8.0, 7.0, 7.0))]
    out = st.select(rows)
    assert out == {"egg_takes.txt": ["rec-20260916-1"], "ball_takes.txt": ["rec-20260922-1"]}


def test_training_is_reproducible(tmp_path, monkeypatch):
    """The same seed gives the same weights, bit for bit (CPU): a published checkpoint can be rebuilt."""
    from lrn import train as tr
    states = []
    for run in ("a", "b"):
        monkeypatch.setattr(tr, "OUT", tmp_path / run)
        tr.train(seed=0, steps=10, batch=64, eval_every=10, device="cpu", n_train=100, n_val=50, world="v1")
        ck = torch.load(tmp_path / run / "models" / "learned_s0.pt", map_location="cpu", weights_only=True)
        states.append(ck["state"])
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_package_lists_its_harnesses():
    """python -m lrn lists every runnable harness with a one-sentence description."""
    from lrn.__main__ import harnesses
    rows = dict(harnesses())
    assert {"train", "gate", "loop", "e5", "tracklets"} <= set(rows) and all(rows.values())


def test_cube_lowest_point_from_its_orientation():
    """E6: how far a cube reaches below its centre: its half-width lying on a face, sqrt(2) times it
    on an edge, sqrt(3) times it on a corner."""
    from lrn.toss import HALF, lowest_point
    c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)                     # 45 degrees about x
    corner = np.array([0.8881, 0.3251, 0.3251, 0.0])                 # a diagonal up: about 54.7 degrees
    got = lowest_point(np.array([[1.0, 0, 0, 0], [c, s, 0, 0]]))
    assert np.allclose(got, [HALF, HALF * np.sqrt(2)], atol=1e-6)
    assert abs(lowest_point(corner / np.linalg.norm(corner)) - HALF * np.sqrt(3)) < 2e-4


def test_contact_layer_rests_a_body_on_its_lowest_point():
    """E6: given how far the body reaches below its centre (r_support), the support contact holds its
    centre that high above the support, not at its half-height."""
    from lrn.loop import Tracker
    from lrn.predict import T
    trk = Tracker(_Contacts([0.0, 0.0, -9.81], e=0.5, rest=True), torch.zeros(1, T, 3), _contact_scene(),
                  r_support=torch.tensor([0.05]))
    _start(trk, [0.0, 0.0, 0.04], [0.0, 0.0, 0.0])
    for _ in range(30):
        trk.predict()
    assert abs(trk.p[0, 2] - 0.05) < 1e-6 and trk.v[0, 2] == 0.0


def test_toss_twin_lands_and_rests():
    """E6's twin: boxes of the cube's size thrown onto a still table land, and end resting on a face."""
    from lrn.toss import HALF, simulate_tosses
    ep = simulate_tosses(50, seed=0)
    assert ep.contact.any(1).all()
    assert np.allclose(ep.pos[:, -1, 2], HALF, atol=1e-3)
    assert np.abs(np.diff(ep.pos[:, -10:], axis=1)).max() < 1e-3          # at rest by the end


def test_tumbling_twin_never_sinks_and_rests_on_a_face():
    """E7's twin: a rigid cube thrown spinning about any axis never goes below the table (its lowest
    corner, from its orientation) and ends at rest on a face."""
    from lrn.toss import HALF, lowest_point, simulate_tumbling
    ep = simulate_tumbling(12, seed=3)
    assert (ep.pos[..., 2] - lowest_point(ep.quat.astype(float)) > -1e-4).all()
    assert np.allclose(ep.pos[:, -1, 2], HALF, atol=2e-4)
    assert np.abs(np.diff(ep.pos[:, -10:], axis=1)).max() < 1e-4
    assert np.abs(ep.omega[:, -1]).max() < 1e-2
    assert ep.contact.any(1).all()


def test_toss_budget_subsets_are_nested():
    """E6b's budgets: the first n training tosses, every field cut alike, the support depth kept."""
    from types import SimpleNamespace

    from lrn.e6b import subset
    from lrn.selfsup import Sequences
    n, F = 12, 20
    seqs = Sequences(torch.randn(n, F, 3), torch.ones(n, F, 3), torch.ones(n, F, dtype=torch.bool),
                     torch.randn(n, 13), 1, torch.zeros(n, dtype=torch.long), torch.rand(n, F))
    obs = SimpleNamespace(seqs=seqs)
    a, b = subset(obs, 5), subset(obs, 10)
    assert len(a) == 5 and len(b) == 10 and a.support_r.shape == (5, F) and a.group.shape == (5,)
    assert torch.equal(a.z, b.z[:5]) and torch.equal(b.scene, seqs.scene[:10])


def test_conveyor_benchmark_scores_like_the_team_and_the_twin_keeps_its_rig():
    """lrn.conveyor: a forecast that is the truth scores zero; a horizon is scored only when an
    observation falls in its last fifth; constant velocity is exact on a straight line; the twin's
    balls stay between their rails and never sink into the belt."""
    from lrn import conveyor as cv
    from lrn import sim
    tk = cv.RigTake("rec-x", "balls", "20260922", 30.0, 200, True, 0.1, 0.05)
    t = np.arange(120) / 30.0
    p = np.stack([0.2 * t - 0.3, 0.01 * t, np.full_like(t, 0.035)], 1)
    tr = cv.Track(tk, t, p, 0.035, np.full(3, 0.035), True, 0.2, np.array([20, 60]))
    exact = np.stack([np.stack([np.interp(t[a] + cv.T_PRED, t, p[:, k]) for k in range(3)], -1)
                      for a in tr.anchors])
    rows = cv.score_track(tr, exact)
    assert all(abs(r[k]) < 1e-9 for r in rows for k in r if k.startswith(("ade", "fde")))
    assert "ade3" in rows[0] and "ade3" not in rows[1]          # from 60, 1.97 s left < 0.8 x 3 s
    rows = cv.score_track(tr, cv.ConstVel().forecast(tr))
    assert max(r["ade1"] for r in rows) < 1e-9
    ep = cv.simulate_twin(64, seed=3, frames=120)
    r = ep.scene[:, sim.S["hz"]]
    assert (np.abs(ep.pos[:, :, 1]) < ep.scene[:, sim.S["rail_w"], None]).all()     # centre between the rails
    assert (ep.pos[:, :, 2] >= r[:, None] - 1e-4).all()


def test_start_head_starts_as_the_loop_scores_like_the_benchmark_and_learns():
    """lrn.start: with its zero last layer the head leaves the loop's forecast unchanged; the window
    ADE is the benchmark's; the loss's gradient reaches the head through the 3 s rollout."""
    import torch

    from lrn import conveyor as cv
    from lrn import start as st
    from lrn.model import load
    net = load("checkpoints/v3-actions/v3_actions_s0.pt", torch.device("cpu")).eval()
    for q in net.parameters():
        q.requires_grad_(False)
    tk = cv.RigTake("rec-x", "balls", "20260922", 30.0, 200, True, 0.1, 0.05)
    t = np.arange(120) / 30.0
    p = np.stack([0.2 * t - 0.3, 0.01 * t, np.full_like(t, 0.035)], 1)
    tr = cv.Track(tk, t, p, 0.035, np.full(3, 0.035), True, 0.2, np.array([20, 60]))
    loop = cv.Loop(net, {}, "x", 1.0)
    ref = loop.forecast(tr)
    w = st.windows(loop, [tr])
    template = loop.anchor_states(tr)
    head = st.StartHead(latent=w["h"].shape[1])
    with torch.no_grad():
        plain, zero = st.forecast(None, template, w), st.forecast(head, template, w)
    assert np.abs(plain.numpy() - ref).max() < 1e-6 and np.abs(zero.numpy() - ref).max() < 1e-6
    a1, a3 = st.ade(plain, w)
    rows = cv.score_track(tr, ref)
    assert abs(float(a1[0]) - rows[0]["ade1"]) < 1e-5 and abs(float(a3[0]) - rows[0]["ade3"]) < 1e-5
    assert torch.isnan(a3[1]) and "ade3" not in rows[1]
    st.loss_fn(st.forecast(head, template, w), w).backward()
    assert head.net[-1].weight.grad.abs().sum() > 0


def test_end_to_end_loss_reaches_every_weight_of_the_loop_model():
    """lrn.start (v4wide_e2e): with no head, the forecast loss's gradient reaches the process model's
    own weights through the 3 s rollout."""
    import torch

    from lrn import conveyor as cv
    from lrn import start as st
    from lrn.model import load
    net = load("checkpoints/v3-actions/v3_actions_s0.pt", torch.device("cpu")).eval()
    tk = cv.RigTake("rec-x", "balls", "20260922", 30.0, 200, True, 0.1, 0.05)
    t = np.arange(120) / 30.0
    p = np.stack([0.2 * t - 0.3, 0.01 * t, np.full_like(t, 0.035)], 1)
    tr = cv.Track(tk, t, p, 0.035, np.full(3, 0.035), True, 0.2, np.array([20, 60]))
    loop = cv.Loop(net, {}, "x", 1.0)
    w = st.windows(loop, [tr])
    st.loss_fn(st.forecast(None, loop.anchor_states(tr), w), w).backward()
    grads = [q.grad for q in net.parameters()]
    assert sum(g is not None and float(g.abs().sum()) > 0 for g in grads) > len(grads) // 2


def test_e7b_recipe_check_flags_divergence_and_non_finite_scores():
    from lrn.e7b import stable

    def c(step, mm):
        return {"step": step, "val_h8_p50_mm": mm, "val_h30_p50_mm": mm}
    assert stable([c(500, 1.0), c(1000, 2.5), c(2500, 0.5), c(3000, 1.4)])   # 2.5 before step 2,000
    assert not stable([c(500, 1.0), c(2500, 0.4), c(3000, 1.3)])             # 3.25x the best after it
    assert not stable([c(500, 1.0), c(1000, float("nan"))])


def test_touch_offset_is_where_the_cube_touches_and_ignores_its_symmetries():
    from lrn.toss import touch_offset
    flat = touch_offset(np.array([1.0, 0, 0, 0]))
    assert np.allclose(flat, [0, 0, -1], atol=1e-6)
    turned = touch_offset(np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]))     # 90 deg about x
    assert np.allclose(turned, [0, 0, -1], atol=1e-5)
    a = np.pi / 8                                                       # 45 deg about x: on an edge
    edge = touch_offset(np.array([np.cos(a), np.sin(a), 0, 0]))
    assert np.allclose(edge, [0, 0, -np.sqrt(2)], atol=1e-4)


def test_an_oriented_latent_model_reads_the_orientation_the_loop_holds():
    from lrn.latent import LatentNet
    from lrn.loop import Tracker
    torch.manual_seed(0)
    net = LatentNet(world_v1=True, orient=True)
    for prm in net.head[-1].parameters():                    # a head that is not zero, to see the input
        torch.nn.init.normal_(prm, std=0.1)
    B = 4
    scene = torch.from_numpy(np.repeat(sim.simulate(1, seed=0, world="v1").scene, B, axis=0))
    hist = torch.zeros(B, 32, 3)
    o = torch.tensor([[0.0, 0, -1]] * 2 + [[0.7, 0, -0.7]] * 2)
    trk = Tracker(net, hist, scene, orient=o)
    trk.predict()
    assert not torch.allclose(trk.p[0], trk.p[2])            # the orientation changes the forecast
    assert torch.allclose(trk.p[0], trk.p[1])
    seen = torch.tensor([True, False, True, False])
    trk.correct(trk.p, seen, o=torch.zeros(B, 3))
    assert torch.equal(trk.orient[1], o[1]) and torch.equal(trk.orient[0], torch.zeros(3))  # held unseen
    plain = LatentNet(world_v1=True)
    assert not plain.reads_orient and plain.cell.input_size == net.cell.input_size - 3
