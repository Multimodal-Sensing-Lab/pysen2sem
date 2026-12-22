# Face Detection & Tracking Examples

PySen2Sem includes runnable, self-contained examples with small synthetic
inputs. They are designed to answer three practical questions: does the model run,
what did it return, and how can those results be inspected outside Python?

| Example | Input | Main outputs |
| --- | --- | --- |
| [`examples/face_detection`](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_detection) | four scene images | annotated PNGs, per-image JSON, `summary.csv`, `run.json` |
| [`examples/face_tracking`](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_tracking) | three 10-second clips | annotated motion MP4, per-frame JSON, track and motion CSVs |
| [`examples/face_analysis`](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_analysis) | the selfie image and the clip | every face stage on an image; per-face blinks and mouth motion over the video |

The generated `results/` directories are ignored by Git. Run the scripts locally,
inspect their outputs, and commit only deliberate documentation assets—not an entire
inference run.

!!! info "Synthetic example assets"
    The contributor confirms that the bundled visuals were generated through Google
    Gemini. The original assets were generated on August 13, 2026, with their people
    and scene imagery created using Nano Banana 2 (Gemini 3.1 Flash Image); exact
    model/date details for two newer motion-diagnostic clips were not recorded. They
    depict no real living people and are
    included for research, evaluation, testing, and documentation. The media is
    dedicated under CC0 1.0 Universal for any copyright and related rights held by
    the contributor; code and documentation remain GPL-3.0-or-later.
    See each example's `README.md` and `data/MEDIA.yml` for the complete notice,
    model scope, SynthID status, and checksums.

## Detect faces in images

From the repository root, after installing PySen2Sem:

```bash
python examples/face_detection/detect_faces.py
```

This processes the bundled selfie, point-of-view, crowd, and VR scenes on CPU. The
model is constructed once and reused for every image. Use CUDA, a different model
size, or your own input like this:

```bash
python examples/face_detection/detect_faces.py --device cuda
python examples/face_detection/detect_faces.py --model n_face --input path/to/images
python examples/face_detection/detect_faces.py --input path/to/one_image.jpg
```

Each annotated image has normal face boxes and confidence labels plus a top-left
panel containing:

- `Faces detected`: the number of [`Instance`][pysen2sem.Instance] objects in
  this image's [`Result`][pysen2sem.Result];
- `Detector`: the exact checkpoint filename, such as `yolov11m-face.pt`;
- `Device`: the requested compute device.

![Face detections in the synthetic point-of-view exercise scene](../images/exercise_class_pov.jpg)

*Example output from the bundled point-of-view scene: seven retained face boxes,
confidence labels, and the run-context panel. This is a qualitative illustration,
not a ground-truth accuracy result.*

### Detection output

```text
examples/face_detection/results/
├── annotated/<scene>__<image>.png
├── predictions/<scene>__<image>.json
├── summary.csv
└── run.json
```

`summary.csv` has one row per input image:

| Field | Meaning |
| --- | --- |
| `image` | relative input path |
| `width`, `height` | decoded image dimensions in pixels |
| `faces_detected` | number of boxes retained after confidence filtering and NMS |
| `mean_confidence`, `minimum_confidence` | summaries of the retained face confidences; blank when none were found |

Each per-image JSON is exactly [`Result.to_json()`][pysen2sem.Result.to_json], so it
reloads with [`Result.from_dict`][pysen2sem.Result.from_dict]:

```json
{
  "task": "face",
  "instances": [
    {"box": [100.0, 120.0, 400.0, 520.0], "confidence": 0.97, "cls": 0, "cls_name": "face"}
  ],
  "names": {"0": "face"}
}
```

Coordinates are `[x1, y1, x2, y2]` pixels. `run.json` records the registry path of the
model, the device, the thresholds, the image and face counts, and the detector's mean
inference time.

### Compare CPU and GPU

The companion benchmark runs the same image, weights, thresholds, and entry point on
both devices:

```bash
python examples/face_detection/compare_cpu_gpu.py
python examples/face_detection/compare_cpu_gpu.py --model n_face --repeats 20
```

It requires CUDA. Each device receives separate warm-up runs; CUDA is synchronized
around every measured `predict()` call so queued kernels are included in the elapsed
time. The output directory `examples/face_detection/results/cpu_vs_gpu/` contains:

| Output | Contents |
| --- | --- |
| `cpu.png`, `gpu.png` | final annotated result and mean timing for each device |
| `side_by_side.jpg` | the two annotated results on one canvas, the compact documentation preview |
| `comparison.json` | timing statistics per device, the speed-up, and the agreement of the two box sets (one-to-one IoU matching) |

![CPU and CUDA face-detection comparison](../images/side_by_side.jpg)

*Example run with `yolov11m-face.pt`: CPU (left) and CUDA (right) retained the
same seven face boxes. The displayed mean timings of 152.2 ms and 15.1 ms belong only to the
machine and configuration used for this run; reproduce the benchmark on your own
hardware before drawing performance conclusions.*

The reported speed-up is local evidence, not a portable benchmark: GPU model, CPU,
PyTorch/CUDA versions, image size, thermal state, and repeat count all affect it.

## Track faces in a video

Run the complete bundled clip:

```bash
python examples/face_tracking/track_faces.py
```

Add `--show` only when a desktop window is available:

```bash
python examples/face_tracking/track_faces.py --device cuda
python examples/face_tracking/track_faces.py --input path/to/video.mp4 --show
python examples/face_tracking/track_faces.py --motion-overlay-position bottom_right
python examples/face_tracking/track_faces.py --track-motion-signal cumulative
python examples/face_tracking/track_faces.py --camera-horizontal-fov 68 --codec mp4v
python examples/face_tracking/track_faces.py --strict-affine-compensation \
  --output-dir examples/face_tracking/results/strict_affine
```

This is **tracking by detection**, and it is plain composition of two predictors
through the core [`Video`][pysen2sem.Video] pipeline — the same pattern as
`examples/pose_video.py` and `examples/tracker_aided_pose_video.py`:

```python
detector = s2s.Face(model=..., conf=..., iou=..., device=...)
tracker  = s2s.Tracker(s2s.TrackerConfig(tracker_type="ocsort", classes=[0]))
video    = s2s.Video(
    source=...,
    detector=detector,
    tracker=tracker,
    output_dir=...,
    output_codec="mp4v",
    camera_motion=True,
    camera_horizontal_fov_degrees=70.0,
    camera_stationary_translation_threshold_px=1.0,
    camera_stationary_rotation_threshold_degrees=0.05,
    camera_stationary_scale_threshold=0.001,
    foreground_parallax_compensation=True,
    track_residual_deadband_px=0.75,
    plot_camera_motion=True,
    camera_motion_position="bottom_right",
    plot_track_motion=True,
    track_motion_signal="delta",
    track_motion_position="bottom_right",
)
results  = video.run(output_video, output_json)
```

`Video` runs the face detector per frame, feeds the boxes to the stateful tracker,
estimates the dominant background image transform, and separates each tracked
face-centre displacement into camera-predicted and residual components. It draws IDs,
trails, a normalized per-frame residual-face-motion plot, and a camera-motion plot
containing background X/Y pixels plus equivalent yaw/pitch/roll. Both panels use the
bottom-right stack by default. It writes the annotated video with `mp4v` by default and returns one
[`FrameResult`][pysen2sem.FrameResult] per frame whose instances carry persistent
track `id`s (`task="track"`). The script then derives track and motion CSVs from those
results.

The face count and active-track count can differ. A new detector box may need a few
frames before a tracker reports it, and a tracker may temporarily retain an object
through a missed detection.

### Tracking output

| Output | Contents |
| --- | --- |
| `*_tracked_motion.mp4` | boxes, temporary IDs, trails, adjusted per-frame face ΔX/ΔY (or cumulative trajectory), and camera pixel/angle plots; source audio is not copied |
| `*_motion_result.json` | serialized [`VideoResults`][pysen2sem.VideoResults] with tracked `instances` and `motion` per frame |
| `*_tracks.csv` | one row per active track per frame: time, ID, box, confidence and class |
| `*_camera_motion.csv` | one row per frame: fit validity, background X/Y, image rotation/scale, equivalent yaw/pitch/roll, calibration metadata and feature/inlier counts |
| `*_face_motion.csv` | one row per tracked face per frame: observed and affine-camera motion, raw affine residual, effective camera/parallax/noise adjustments, method, and final residual signals |

One JSON frame record has this shape:

```json
{
  "frame_id": 42,
  "timestamp": 1.75,
  "task": "track",
  "instances": [
    {"box": [100.0, 120.0, 180.0, 220.0], "confidence": 0.94, "cls": 0, "id": 1}
  ],
  "motion": {
    "camera": {
      "valid": true,
      "dx_px": 2.1,
      "dy_px": -0.8,
      "scale": 1.001,
      "yaw_degrees": -0.11,
      "pitch_degrees": -0.04,
      "roll_degrees": -0.12,
      "angle_method": "horizontal_fov_degrees"
    },
    "tracks": [{
      "track_id": 1,
      "camera_delta_px": [2.1, -0.8],
      "raw_residual_delta_px": [0.8, 0.3],
      "stationary_adjustment_px": [0.0, 0.0],
      "parallax_adjustment_px": [0.3, 0.1],
      "compensation_method": "affine+aligned_parallax",
      "residual_delta_px": [0.5, 0.2]
    }]
  }
}
```

This is the same per-frame schema every `Video` pipeline produces (see the
[Video guide](video.md)), so the output feeds any tooling that already consumes
PySen2Sem results.

### Camera-compensated face motion

For the previous centre $p_{t-1}$, current centre $p_t$, and robust background affine
transform $A_t$, the strict residual is $p_t - A_t p_{t-1}$. The JSON and CSV retain
that `raw_residual_delta_px` plus the observed delta, affine prediction, any aligned
parallax/noise adjustment, the effective attributed camera component, and the final
residual. This makes the example's heuristic auditable. Normalized X uses image width;
normalized Y uses image height. A separate residual log-scale signal compares face-box
size change with the global affine zoom.

The example plots per-frame final ΔX/ΔY by default so a short error does not integrate
into a permanently shifted trajectory. Use `--track-motion-signal cumulative` when an
adjusted position trace is preferred. Both forms remain in CSV/JSON regardless of the
overlay choice.

The runnable example classifies reliable sub-pixel background drift as stationary,
uses a detector-noise deadband, and can attribute aligned foreground residual to depth
parallax during strong camera translation. Run `--strict-affine-compensation` to
disable all three. The library API keeps them disabled by default.

The foreground adjustment can remove genuine subject motion parallel to the camera,
because that motion and depth parallax are ambiguous in monocular video. It remains a
2-D heuristic, not calibrated 3-D displacement or a biometric measurement. Raw fields
are deliberately retained for analyses where the ambiguity matters.

The camera panel's upper axis is direct image motion in pixels/frame. Its lower axis is
in degrees: roll is the opposite of apparent background rotation, while yaw/pitch use
the focal length derived from `--camera-horizontal-fov`. The bundled clips' default
70° field of view is explicitly assumed because the synthetic sources are uncalibrated.
Camera translation and parallax can mimic yaw/pitch, so these values are equivalent
image-motion angles, not recovered 3-D camera pose. Replace 70° with your lens's actual
field of view, or use `camera_focal_length_px=(fx, fy)` in the library API.

For the full equations, sign conventions, validity rules, panel-position arguments,
and H.264 troubleshooting, see
[Camera Motion and Compensated Tracks](camera-motion.md).

### Opposite motion diagnostics

Two bundled clips exercise complementary cases:

```bash
python examples/face_tracking/track_faces.py --model n_face \
  --input examples/face_tracking/data/static_person_camera_moved.mp4
python examples/face_tracking/track_faces.py --model n_face \
  --input examples/face_tracking/data/static_camera_person_head_motion.mp4
```

The first intends a still central subject while the camera moves left/right,
up/down, and diagonally. The second intends a fixed camera while the subject makes
clear pitch/yaw/roll head movements. The generation intent is useful for regression
inspection, but neither clip contains measured camera or head-pose ground truth; small
synthetic shimmer and geometrically inconsistent motion can occur. The
[example README](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_tracking#motion-diagnostic-clips)
records the full sequence, strict-versus-adjusted reference measurements, and media
provenance.

!!! warning "A track ID is not identity recognition"
    An ID is a temporary association inside one tracker run. It can change after a
    long occlusion, exit/re-entry, or association error. It is neither a name nor a
    biometric identity and must not be described as face recognition.

## How to interpret the examples

The bundled media is synthetic and carries no ground-truth boxes or tracks. A missed
face, extra box, or ID switch is useful qualitative evidence for debugging, but it is
not enough to calculate accuracy. Use a labelled benchmark and a fixed evaluation
protocol for claims about precision, recall, average precision, or tracking metrics;
the [face validation guide](../validation/face-analysis.md) explains the separation.

## Analyse faces

The [face analysis examples](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_analysis)
go beyond boxes and tracks. `analyze_image.py` chains every
[face stage](face.md) on the selfie and prints each face's head pose, expression,
eye and mouth aspect ratios, iris position and gaze. `analyze_video.py` runs the stages
inside `Video` on the tracking clip and reports each face's blinks, blink rate and
mouth movement with the [face signals](signals.md#face-signals):

```bash
pip install "pysen2sem[face]"
python examples/face_analysis/analyze_image.py
python examples/face_analysis/analyze_video.py --gaze
```

![Face analysis stages on one frame of the tracking clip](../images/face_analysis_video.jpg)

*One frame of the annotated video written by `analyze_video.py --gaze`: face boxes, the
outline of the face mesh, the head orientation axes, the gaze direction (yellow arrow)
and the expression category with its score. The small faces in the background receive
low scores. This is a qualitative illustration on a computer-generated clip, not an
accuracy result.*
