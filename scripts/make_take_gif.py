"""An animation of a real recording in the Rerun viewer, for the README.

    python scripts/make_take_gif.py PATH/TO/TAKE --launch        # opens the capture viewer: set it up
    python scripts/make_take_gif.py PATH/TO/TAKE --capture       # -> docs/img/real_take.gif

1. A recording is written (out/take_anim.rrd): the fused point cloud, the object's measured path,
   the model's belief (v3, told the object is a sphere between the take's guide rails) and its
   0.5 s forecast from every frame, with a blueprint (a 3D view, the forecast's speed, the timeline).
2. A Rerun viewer window opens it (its own port and settings: a viewer you have open, and your
   saved settings, are not touched); for every frame the time cursor is moved and the whole
   interface is screenshot. The window closes when done.
3. The screenshots are assembled into a GIF.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from lrn import take as tk
from lrn.loop import Tracker
from lrn.model import OUT, default_checkpoint, load
from lrn.predict import T

BLUE, ORANGE, WHITE = (60, 150, 255), (255, 140, 50), (240, 240, 240)


def track(take: tk.Take) -> tuple[dict, dict, dict, float]:
    """v3 over the take (labelled points, centroid) -> per frame: belief, 0.5 s forecast; the measurement."""
    meas = tk.measure(take, "labels")
    seen = meas["seen"]
    idx = np.flatnonzero(seen)
    z = torch.from_numpy(meas["centroid"])
    ext = np.median(meas["extent"][seen], 0)
    scene = tk.scene_vector(ext, 0.75, shape=1, rail_w=take.belt_half if take.rails else 0.0,
                            rail_h=take.rail_h)
    net = load(default_checkpoint(), torch.device("cpu"))
    R = torch.full((1, 3), 1e-4)
    trk = Tracker(net, z[idx[0]][None, None].expand(1, T, 3).clone(), scene, q_scale=2.0)
    trk.reset(torch.tensor([0]), z[idx[0]][None], R)
    belief, forecast = {}, {}
    sub = max(1, round(60 / take.fps))
    with torch.no_grad():
        for f in range(idx[0] + 1, idx[-1] + 1):
            for k in range(sub):
                trk.predict()
                if k < sub - 1:
                    trk.correct(trk.p, torch.tensor([False]))
            trk.correct(z[f][None], torch.tensor([bool(seen[f])]), R)
            belief[f] = trk.p[0].numpy().copy()
            c = tk._clone(trk)
            path = [c.p[0].numpy().copy()]
            for _ in range(30):
                c.predict()
                c.correct(c.p, torch.tensor([False]))
                path.append(c.p[0].numpy().copy())
            forecast[f] = np.array(path)
    return belief, forecast, meas, float(np.mean(ext))


def write_recording(take: tk.Take, frames: range, path: Path, app_id: str, eye: tuple, target: tuple) -> None:
    """The recording, with its blueprint: one 3D view "world" in a tab container, the camera at
    `eye` looking at `target` (the take's belt frame), the timeline and its streams expanded."""
    import rerun as rr
    import rerun.blueprint as rrb
    belief, forecast, meas, r = track(take)
    rr.init(app_id)
    rr.save(str(path))
    rr.send_blueprint(rrb.Blueprint(
        rrb.Tabs(rrb.Spatial3DView(origin="/world", name="world",
                                   eye_controls=rrb.EyeControls3D(position=eye, look_target=target,
                                                                  eye_up=(0, 0, 1)))),
        rrb.TimePanel(state="expanded"), rrb.BlueprintPanel(state="expanded"),
        rrb.SelectionPanel(state="collapsed")), make_active=True, make_default=True)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for f in frames:
        rr.set_time("frame", sequence=f)
        fr = take.frame(f)
        obj = np.isin(fr.label, tk.OBJECT_LABELS)
        keep = obj | (take.in_box(fr.xyz) & (np.arange(len(fr.xyz)) % 2 == 0))
        rr.log("world/points", rr.Points3D(fr.xyz[keep], colors=fr.rgb[keep], radii=0.0012))
        seen = [g for g in range(max(frames.start, f - 20), f + 1) if meas["seen"][g]]
        if len(seen) > 1:
            rr.log("world/measured", rr.LineStrips3D([take.from_model(meas["centroid"][seen])],
                                                     colors=[WHITE], radii=0.004))
        if f in belief:
            # the belief sphere, 75 % transparent
            rr.log("world/belief", rr.Ellipsoids3D(centers=[take.from_model(belief[f])],
                                                   half_sizes=[(r, r, r)], colors=[BLUE + (64,)],
                                                   fill_mode="solid"))
            fc = take.from_model(forecast[f])
            rr.log("world/forecast", rr.LineStrips3D([fc], colors=[ORANGE], radii=0.007))
            rr.log("world/forecast_end", rr.Points3D([fc[-1]], colors=[ORANGE], radii=0.016))
    rr.disconnect()                                           # flush the file before it is opened


def viewer_home(tmp: Path, theme: str) -> dict:
    """A private home directory for the capture viewer: your viewer's settings with the theme set.
    Your own settings and saved blueprints are not read back or written."""
    import os
    import re
    src = Path.home() / "Library" / "Application Support" / "rerun"
    dst = tmp / "Library" / "Application Support" / "rerun"
    (dst / "blueprints").mkdir(parents=True)
    if (src / "app.ron").exists():
        ron = (src / "app.ron").read_text()
        ron = re.sub(r"theme_preference:\w+", f"theme_preference:{theme}", ron)
        (dst / "app.ron").write_text(re.sub(r"theme:(Dark|Light)", f"theme:{theme}", ron))
    return {**os.environ, "HOME": str(tmp)}


def connect(port: int, tries: int = 60):
    from rerun.experimental import ViewerClient
    for _ in range(tries):
        try:
            client = ViewerClient.connect(f"rerun+http://127.0.0.1:{port}/proxy")
            client.viewer_state()
            return client
        except Exception:
            time.sleep(0.5)
    raise SystemExit(f"no Rerun viewer on port {port}: run with --launch first")


def launch(rrd: Path, size: str, port: int, env: dict) -> None:
    """Open the capture viewer on the recording and leave it running (resize it, set the view)."""
    exe = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")
    subprocess.run(["pkill", "-f", f"rerun.*--window-size.*--port {port}"], check=False)
    time.sleep(0.5)
    subprocess.Popen([exe, "--hide-welcome-screen", "--window-size", size, "--port", str(port)],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, start_new_session=True)
    client = connect(port)
    client.open_url(str(rrd.resolve()))


def capture(frames: range, port: int, outdir: Path) -> list[Path]:
    """Screenshot the running viewer at each frame: only the time cursor moves (the window size,
    layout and camera are whatever the viewer shows)."""
    client = connect(port, tries=4)
    shots = []
    for f in frames:
        client.set_time("frame", sequence=f)
        time.sleep(0.5)
        p = outdir / f"f{f:04d}.png"
        for attempt in range(6):                              # a window in the background can
            try:                                              # delay its next frame
                client.save_screenshot(str(p))
                break
            except TimeoutError:
                client.set_time("frame", sequence=f)
                time.sleep(1.0 + attempt)
        else:
            raise TimeoutError(f"no screenshot for frame {f}")
        for _ in range(50):                                   # the file appears asynchronously
            if p.exists() and p.stat().st_size > 0:
                break
            time.sleep(0.1)
        shots.append(p)
        print(f"frame {f}", flush=True)
    client.set_time("frame", sequence=frames.start)
    return shots


def make_gif(shots: list[Path], out: str, fps: float, width: int | None, colors: int) -> None:
    from PIL import Image
    imgs = [Image.open(p).convert("RGB") for p in shots]
    if width:
        imgs = [im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in imgs]
    pal = imgs[len(imgs) // 2].quantize(colors=colors, method=Image.MEDIANCUT)
    frames_q = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    frames_q[0].save(out, save_all=True, append_images=frames_q[1:], duration=round(1000 / fps), loop=0,
                     optimize=True)
    print(f"-> {out} ({Path(out).stat().st_size / 1e6:.2f} MB, {len(shots)} frames, {imgs[0].size})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("take")
    ap.add_argument("--launch", action="store_true",
                    help="write the recording, open the capture viewer and stop (set it up by hand)")
    ap.add_argument("--capture", action="store_true", help="screenshot the capture viewer, build the GIF")
    ap.add_argument("--frames", type=int, nargs=2, default=(106, 178))
    ap.add_argument("--step", type=int, default=5, help="one screenshot every n frames")
    ap.add_argument("--out", default="docs/img/real_take.gif")
    ap.add_argument("--size", default="1000x830", help="initial viewer window, logical points")
    ap.add_argument("--width", type=int, default=None, help="resize the GIF to this width (default: as shot)")
    ap.add_argument("--colors", type=int, default=128)
    ap.add_argument("--fps", type=float, default=None, help="GIF rate (default: real time, 30 / step)")
    ap.add_argument("--port", type=int, default=9877)
    ap.add_argument("--theme", default="Light", choices=("Light", "Dark"))
    ap.add_argument("--app-id", default="lerealitynet_take_anim")
    ap.add_argument("--eye", type=float, nargs=3, default=(-0.5, 0.46, 0.53),
                    help="initial camera position, the take's belt frame (m)")
    ap.add_argument("--target", type=float, nargs=3, default=(0.02, -0.1, 0.0))
    a = ap.parse_args()
    take = tk.Take(a.take)
    rrd = OUT / "take_anim.rrd"
    if a.launch or not a.capture:
        frames = range(a.frames[0], a.frames[1] + 1)
        rrd.parent.mkdir(parents=True, exist_ok=True)
        write_recording(take, frames, rrd, a.app_id, tuple(a.eye), tuple(a.target))
        home = OUT / "rerun_home"                              # the capture viewer's own settings
        shutil.rmtree(home, ignore_errors=True)
        launch(rrd, a.size, a.port, viewer_home(home, a.theme))
        print(f"-> {rrd}; capture viewer open on port {a.port}. Set it up, then run with --capture.")
    if a.capture:
        with tempfile.TemporaryDirectory() as tmp:
            shots = capture(range(a.frames[0], a.frames[1] + 1, a.step), a.port, Path(tmp))
            make_gif(shots, a.out, a.fps or take.fps / a.step, a.width, a.colors)


if __name__ == "__main__":
    main()
