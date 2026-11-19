# Recorded takes: the data format

LeRealityNet reads real recordings in the format of Movendi's multi-camera capture pipeline,
`movendi-cloudtake-1`; any recordings converted to it run through the same code. A take is one directory covering a few seconds of a conveyor, seen by
several calibrated stereo cameras and fused into one point cloud per instant.
`lrn/take.py` reads it (`Take`), writes it (`write_take`) and exports simulated scenes in it
(`export_sim`), so code written against simulated takes runs unchanged on real ones.

```
rec-YYYYMMDD-HHMMSS/
  index.json          the take's index (below)
  calibration.json    the cameras' intrinsics and poses
  clouds/<t_ns>.npz   one fused cloud per instant
  meta.json, take.json, *.mcap    the raw capture (images, depth, labels, motor): not read by LeRealityNet
```

## Frame and units

Metres, in the **belt frame**: z = 0 on the belt surface, +z up. The belt carries objects toward
its **-x**. The simulator's belt carries them toward +x, so `lrn/take.py` turns the belt frame by
180 degrees about z (`MODEL_FROM_BELT`) before the process model sees it. Timestamps are integer
nanoseconds.

## index.json

| key | content |
|---|---|
| `format` | `"movendi-cloudtake-1"` |
| `frames` | list of `{"file": "clouds/<t_ns>.npz", "n_points": int, "t_ns": int}`, in time order |
| `cameras` | per camera serial: `id` (the value in the clouds' `cam` column), `T_world_cam` (4 x 4, camera to belt frame; camera axes x right, y down, z forward) and `intrinsics` (fx, fy, cx, cy, width, height, baseline_m) |
| `box` | optional: the belt region. `box_to_belt` (4 x 4), `min` and `max` (box frame, m) |
| `clouds` | `cameras` (serials in `id` order), `frames`, `labelled`, `source` |
| `fusion` | how the clouds were made (voxel size, depth range, confidence threshold) |

If `index.json` has no `cameras`, `calibration.json` gives them, with the same fields.

## clouds/<t_ns>.npz

| array | shape, type | content |
|---|---|---|
| `xyz` | (N, 3) float32 | points in the belt frame, m |
| `cam` | (N,) uint8 | the camera that saw the point (`id` in the index) |
| `label` | (N,) uint8 | per-point semantic label (below) |
| `intensity` | (N,) uint8 | the depth map's confidence at that pixel |
| `rgb` | (N, 3) uint8 | the left eye's colour |
| `t_ns` | () int64 | the instant |

The first takes come from a Movendi Reality Engine running Movendi's IRIS software. They are fused
from four cameras on a 3 mm voxel grid, at 30 fps and about 170,000 points per frame.

## Labels

Per-point labels come from the capture's segmentation. The value of a class is set by the capture
pipeline. In the takes seen so far, the values behave like this; the class names below are
inferred from the data, to be confirmed:

| value | behaviour in the takes | used as |
|---|---|---|
| 0 | static, low confidence, everywhere | unknown |
| 1 | static, z ~ 0, the brightest surface | belt |
| 2 | moves along the belt; also an operator's hands | **object** (`OBJECT_LABELS`); hands and touching objects are filtered out by shape (`lrn/tracklets.py`, `single_object`) |
| 3 | static, up to 16 cm | structure |
| 4 | static, up to 20 cm (rails and frame) | structure |

Labels are optional: `python -m lrn.take TAKE --mode motion` finds moving objects without them.
The static part of the scene is the voxels occupied in at least half the frames.

## What LeRealityNet does with a take

`python -m lrn.take TAKE [--mode labels|motion] [--save out/take.rrd]`:
1. Per frame, the foreground points (labelled objects, or what is not static) are clustered.
   The largest cluster is the object's observation: its centroid, extent, and PointObsNet's
   learned measurement.
2. The reality-model loop tracks it at the model's 60 Hz: a 30 fps take is two predictions per
   observation.
3. With no ground truth, the loop scores itself against observations it has not seen yet:
   innovation (NIS), open-loop forecasts at 0.25 s and 0.5 s, and a 0.5 s hide mid-track.

## Contributing takes

Takes in this format can be scored as they are. What helps most:
- many short takes with objects that move differently, rather than one long take;
- calibration and the belt region with every take;
- a note of the belt speed if it is known (the motor stream records only the run bit).
