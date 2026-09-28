# Measuring the rig's contact parameters: drop and tilt tests

*For the team at the conveyor rig. About 2 hours for one person. The results feed the physics-given
model directly (`scripts/rig_params.py` turns the filled templates into the values it reads).*

## Why

The model that knows the laws of motion needs a handful of numbers about the rig: how bouncy the balls
are, how much they roll and slide, how fast the belt runs. Estimated from the 30 fps recordings, the
belt speed was usable, the bounciness and rolling resistance were rough, and the sliding friction could
not be estimated at all: a ball stops slipping in about 12 ms, less than one camera frame. These tests
measure them directly.

| what | symbol | test | estimated so far from the recordings |
|---|---|---|---|
| belt speed | vb | 1. timed belt mark | 0.165 m/s (from the balls' motion, a proxy) |
| bounciness on the belt | e (belt) | 2. drop test | - |
| bounciness against a rail | e (rail) | 3. rail impact | 0.22 (quartiles 0.10-0.36) |
| rolling resistance | crr | 4. tilt test, rolling | 0.022 (quartiles 0.012-0.039) |
| sliding friction | mu | 5. tilt test, held ball | cannot be estimated at 30 fps |

## What you need

- **Balls:** 5 of the plastic balls used in the recordings, numbered B1-B5 with a marker. They are
  irregular, so the tests use several balls and several orientations.
- **Scale** (0.1 g), **calipers**.
- **A phone that films slow motion** (240 fps or more), on a small tripod.
- **A scale board:** a ruler or a printed 1 cm grid, taped vertically behind the drop point, and one
  flat on the belt for overhead shots.
- **A digital inclinometer** (or a phone level app) reading 0.1 degree.
- **A flat board** about 60 x 30 cm covered with a piece of the belt material, or a belt section you
  can tilt; blocks or a lab jack to raise one end slowly.
- **A holder that stops a ball turning** (test 5): a light 3D-printed cup, a paper-clip fork, or two
  balls taped together, so the ball can slide but not roll.
- **Tape measure, stopwatch.**

Before starting: **stop the belt and lock it out** for tests 2-5 unless a step says it runs. Keep hands
out of the belt when it runs.

## 0. The balls (5 minutes)

For each ball B1-B5: mass (g), and its diameter along three roughly perpendicular axes (mm). Record in
`balls.csv`. The spread of the diameters says how irregular each ball is.

## 1. Belt speed (10 minutes)

1. Put a bright tape mark across the belt. Mark two fixed points on the frame 1.00 m apart along the belt.
2. Run the belt at the setting used in the recordings.
3. Time the mark over the 1.00 m, **10 times**; or film it overhead at 240 fps and count frames.
4. Record in `belt_speed.csv` (distance, time). If the belt has several speed settings in use, repeat
   for each.

## 2. Drop test: bounciness on the belt (30 minutes)

The height a ball bounces back to, compared with the height it fell from, gives its bounciness:
e = sqrt(rebound height / drop height).

1. Belt stopped. Tape the scale board vertically at the drop point. Put the phone level with the
   board, 1-2 m away, filming at 240 fps, so the whole fall and the first bounce are in frame.
2. Hold the ball at rest with its bottom **0.20 m** above the belt surface (read on the board). Let it
   go without pushing or spinning it (open your fingers).
3. From the video, read the **top of the first rebound** (the ball's bottom at its highest point).
4. **10 drops per ball**, changing the ball's orientation each time (it is irregular). Then repeat at
   **0.40 m**.
5. Record in `drops.csv`: ball, drop height (m), rebound height (m), and whether the ball bounced off
   sideways (irregular balls do; note it, keep the row).

Five balls x 2 heights x 10 drops = 100 drops. If a rebound is too small to read (under about 5 mm),
write 0.

## 3. Rail impact: bounciness against a rail (20 minutes)

The same measurement sideways: the ball's speed toward the rail before the contact, and away from it
after.

1. Belt stopped. Film **from above** at 240 fps, with the grid on the belt next to the rail.
2. Roll the ball across the belt toward the rail, roughly square to it, at a walking-hand pace (0.1-0.5
   m/s, the speeds seen in the recordings). A short ramp (a ruler propped at one end) gives repeatable
   speeds.
3. From the video, measure the speed toward the rail over the 5 frames before the contact, and away from
   it over the 5 frames after (distance moved on the grid / time).
4. **5 impacts per ball, 25 in all.** Record in `rail_impacts.csv`: ball, speed in (m/s), speed out
   (m/s).

## 4. Tilt test, rolling: rolling resistance (20 minutes)

A ball rolls down any slope steep enough to beat its rolling resistance; at the angle where it keeps
rolling at a steady speed, rolling resistance = tan(angle).

1. Lay the belt-material board flat and level (inclinometer at 0.0 degree).
2. Put a ball near the raised end, give it a light nudge, and raise that end slowly, 0.1 degree at a
   time, until a nudged ball **keeps rolling to the end at about the same speed** instead of stopping.
   Read the angle.
3. **4 orientations per ball** (turn the ball a quarter each time), 20 readings in all.
4. Record in `tilt_rolling.csv`: ball, orientation (1-4), angle (degrees).

Expected: around 1 degree (rolling resistance near 0.02). If the balls roll at 0 degree, check the level.

## 5. Tilt test, held ball: sliding friction (20 minutes)

A ball that cannot turn has to slide, and it starts sliding at the angle where tan(angle) = the
friction coefficient.

1. Put the ball in the holder, so it touches the belt material only through its own surface and cannot
   roll. The holder should add little weight and not touch the board.
2. Raise the board slowly until the ball **starts to slide**. Read the angle (static friction).
3. Then find the angle at which, given a nudge, it **keeps sliding at a steady speed** (sliding
   friction). This is the one the model uses.
4. **4 contact spots per ball** (turn it in the holder), 20 of each reading.
5. Record in `tilt_sliding.csv`: ball, spot (1-4), angle to start (degrees), angle to keep sliding
   (degrees).

Expected: tens of degrees (friction 0.2-0.8). If the ball tips out of the holder before sliding, note
it and use a heavier holder base.

## After the tests

1. Put the filled CSV files in `rig_measurements/` (the templates are in `docs/rig_templates/`), with the
   date and the belt setting in `notes.txt`.
2. Run `python scripts/rig_params.py rig_measurements/`. It prints each parameter with its spread and
   the line to pass to the model, for example:
   `python -m lrn.e2c_real TAKES --set g=9.81 vb=0.172 e=0.31 mu=0.46 crr=0.019 --no-identify`.
3. Send the folder (a few kB) with a short note. The videos are useful if a number looks odd, but are
   not needed for the parameters.

## Things that would make the numbers wrong

- **Dropping with a push or a spin:** open the hand, do not throw. Discard drops that visibly spin.
- **Reading the ball's centre instead of its bottom** on the board: measure heights at the bottom.
- **A board that is not level at zero:** zero the inclinometer on the board itself.
- **A dusty or wet belt:** clean it as it is in normal use, and note its state.
- **Only one ball, or one orientation:** the balls are irregular; their spread is part of the result.
