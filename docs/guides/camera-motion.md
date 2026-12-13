# Camera Motion and Compensated Tracks

PySen2Sem can estimate the dominant motion of the image background, export that
motion as a time series, and separate it from the observed motion of every tracked
face or object. This is useful when a hand-held or moving camera makes a stationary
person appear to move in image coordinates.

The implementation is deliberately a **2-D image-motion model**. It does not turn a
single uncalibrated RGB video into metric 3-D camera pose.

![Camera motion separated from head motion in two diagnostic clips](../images/camera_vs_head_motion.jpg)

*One frame of each bundled diagnostic clip, with both plots enabled. Top: the camera
moves and the person stays still. The background fit takes the motion (upper plot), and
the tracked face stays close to zero after compensation (lower plot). Bottom: the camera
is fixed and the head moves. The camera plot stays flat and the motion appears in the
face track. Short residual spikes remain, and the README of the face tracking example
quantifies them. The clips are computer-generated and show no real person.*

## Complete `Video` configuration

```python
import pysen2sem as s2s

video = s2s.Video(
    source="clip.mp4",
    detector=face_detector,
    tracker=tracker,

    # Compute and serialize the motion signals.
    camera_motion=True,

    # Optional noise/parallax policy. These options default to disabled in the API.
    camera_stationary_translation_threshold_px=1.0,
    camera_stationary_rotation_threshold_degrees=0.05,
    camera_stationary_scale_threshold=0.001,
    foreground_parallax_compensation=True,
    track_residual_deadband_px=0.75,

    # Camera/background plot: dx/dy pixels and yaw/pitch/roll degrees.
    plot_camera_motion=True,
    camera_horizontal_fov_degrees=60.0,  # replace with the camera's actual HFOV
    camera_motion_position="bottom_right",

    # Per-track plot: adjusted face-centre X/Y.
    plot_track_motion=True,
    track_motion_ids=[1, 4],             # omit to select the first three tracks
    track_motion_signal="delta",         # or "cumulative" trajectory (API default)
    track_motion_position="bottom_right",

    # Avoid probing H.264 on machines where it is not installed.
    output_codec="mp4v",
)

results = video.run("motion.mp4", "motion.json")
```

Both position arguments accept `"top_right"` and `"bottom_right"`. When both
plots use the same corner, the shared panel stack keeps them from overlapping. A
bottom stack grows upward from the bottom-right corner.

`plot_camera_motion=True` and `plot_track_motion=True` both enable the underlying
analysis automatically. `plot_track_motion` needs a tracker; the global camera plot
does not.

## What the estimator measures

For each pair of processed frames, [`CameraMotionEstimator`][pysen2sem.signals.CameraMotionEstimator]:

1. detects Shi–Tomasi features outside all detected moving-object boxes (the detector
   boxes and, when a `face=` detector runs, its face boxes);
2. follows them with pyramidal Lucas–Kanade optical flow;
3. removes tracks that fail a forward/backward consistency check; and
4. fits a partial-affine transform with RANSAC.

The transform maps a point in the previous frame to the current frame. It captures
dominant image translation, in-plane rotation, and uniform scale/zoom without the
extra degrees of freedom of a homography.

For a previous tracked-box centre $p_{t-1}$, current centre $p_t$, and background
transform $A_t$:

$$
\begin{aligned}
\Delta p_{\mathrm{observed}} &= p_t - p_{t-1} \\
\Delta p_{\mathrm{camera}} &= A_t p_{t-1} - p_{t-1} \\
\Delta p_{\mathrm{residual}} &= p_t - A_t p_{t-1}
\end{aligned}
$$

The residual is the part of the tracked centre motion not explained by the dominant
background transform. It can still contain detector jitter, parallax, non-rigid face
motion, rolling shutter, and real motion in depth.

## Stationary-camera and foreground adjustments

A good robust fit can report coherent sub-pixel movement on a fixed camera because of
compression, generated-video shimmer, or optical-flow quantization. Configure all
three stationary thresholds to define a conservative zero-motion region:

```python
camera_stationary_translation_threshold_px=1.0
camera_stationary_rotation_threshold_degrees=0.05
camera_stationary_scale_threshold=0.001
```

When a reliable fit is within every threshold, the result remains `valid=True`, its
feature/inlier diagnostics are retained, `status` becomes `"stationary"`, and the
returned transform is exact identity. The thresholds are all zero by default, which
disables this policy.

A different problem occurs during camera translation: a near foreground face usually
has a larger optical-flow magnitude than a distant background. No single global affine
transform can fit both depths. `foreground_parallax_compensation=True` enables a gated
heuristic for tracked objects. It activates only when camera motion is strong and
translation-dominant and the observed foreground motion has a plausible magnitude and
direction aligned with the independent background estimate. Only the aligned part of
the raw residual is attributed to parallax.

For observed motion $o$, fitted affine camera prediction $c$, stationary-gate
adjustment $s$, aligned parallax adjustment $a$, and optional noise-floor vector $n$:

$$
r_{\mathrm{affine}} = o-c, \qquad
c_{\mathrm{effective}} = c+s+a+n, \qquad
r_{\mathrm{final}} = o-c_{\mathrm{effective}}
$$

Every term is exported:

| Field | Meaning |
| --- | --- |
| `camera_delta_px` | independent background-affine prediction $c$ |
| `raw_residual_delta_px` | strict affine residual $r_{\mathrm{affine}}$ |
| `stationary_adjustment_px` | fitted-to-identity change $s$ when the camera gate activates |
| `parallax_adjustment_px` | aligned foreground adjustment $a$; zero when its gate does not activate |
| `noise_suppression_px` | residual assigned to the configured noise floor $n$ |
| `effective_camera_delta_px` | total attributed non-subject component $c+s+a+n$ |
| `residual_delta_px` | final signal $r_{\mathrm{final}}$ used by the overlay and cumulative trajectory |
| `compensation_method` | applied stages, for example `affine+aligned_parallax+deadband` |

Set `track_residual_deadband_px` to suppress final vector magnitudes at or below a
known detector/noise floor. It is also zero (disabled) by default.

!!! warning "Monocular ambiguity"
    The aligned adjustment is not a depth estimate. Real subject motion parallel to
    strong camera motion is indistinguishable from parallax in a single RGB view and
    can be removed by the heuristic. Keep it disabled for strict measurements, or
    retain and inspect `raw_residual_delta_px` alongside the adjusted signal. Use
    calibrated depth, multi-view geometry, visual-inertial odometry, or another sensor
    when the distinction must be physical rather than heuristic.

## Pixel and normalized signals

The camera panel's upper plot contains the per-frame displacement of the image centre:

| Signal | Unit | Positive direction |
| --- | --- | --- |
| `dx_px` | pixels/frame | background moves right |
| `dy_px` | pixels/frame | background moves down |
| `rotation_degrees` | degrees/frame | apparent background rotates clockwise on screen |
| `scale` | ratio/frame | image expands when greater than `1` |

Each tracked-object record retains the observed, raw affine, adjustment, effective
camera, and final residual fields described above. It also provides final residual X as
a fraction of frame width and residual Y as a fraction of frame height. Set
`track_motion_signal="delta"` to plot those per-frame normalized values, or
`"cumulative"` (the API default) for the integrated adjusted trajectory. Per-frame
motion avoids turning small residual errors into persistent drift; cumulative position
is useful when the trajectory itself is the quantity of interest.

Missing values are meaningful. The first frame has `status="initializing"`; an
unreliable background fit or a track that was absent in the previous processed frame
also produces unavailable deltas. Do not replace those values with zero: zero means a
valid stationary measurement, while `null`/a blank CSV cell means not measured.

## Yaw, pitch, and roll

Roll is available from the in-plane affine rotation. Yaw and pitch require camera
intrinsics. Supply either:

```python
# Convenient when the lens field of view is known. fy = fx (square pixels) is assumed.
camera_horizontal_fov_degrees=60.0

# Or supply calibrated focal lengths in pixels.
camera_focal_length_px=(fx, fy)
```

The two options are mutually exclusive. For horizontal frame size $W$ and horizontal
field of view $\alpha$:

$$
f_x = \frac{W/2}{\tan(\alpha/2)}, \qquad f_y = f_x
$$

The affine centre displacement is then expressed as an equivalent pure-rotation angle:

$$
\mathrm{yaw} = -\arctan(\Delta x/f_x), \qquad
\mathrm{pitch} = \arctan(\Delta y/f_y), \qquad
\mathrm{roll} = -\theta_{\mathrm{image}}
$$

The exported convention is:

| Angle | Positive direction |
| --- | --- |
| `yaw_degrees` | camera turns right |
| `pitch_degrees` | camera turns up |
| `roll_degrees` | opposite the apparent background image rotation |

!!! warning "Equivalent angles are not recovered 3-D pose"
    A camera translation, scene depth differences, and camera rotation can produce
    similar monocular optical flow. `yaw_degrees` and `pitch_degrees` therefore mean
    “the pure rotation that would produce this centre displacement under the supplied
    focal length.” They are useful visualization signals, but not a visual-odometry or
    calibrated pose result. The `angle_method`, `focal_length_px`, and
    `horizontal_fov_degrees` fields are serialized so this assumption remains visible.

Without focal length or field of view, yaw and pitch remain `null`; roll is still
plotted. For physical pose, use calibrated visual odometry/SLAM, an IMU, or another
sensor appropriate to the accuracy claim.

## Result schema

With camera motion enabled, every [`FrameResult`][pysen2sem.FrameResult] contains a
`motion` object:

```json
{
  "motion": {
    "camera": {
      "valid": true,
      "status": "ok",
      "dx_px": 2.1,
      "dy_px": -0.8,
      "rotation_degrees": 0.12,
      "scale": 1.001,
      "fitted_dx_px": 2.1,
      "fitted_dy_px": -0.8,
      "fitted_rotation_degrees": 0.12,
      "fitted_scale": 1.001,
      "yaw_degrees": -0.11,
      "pitch_degrees": -0.04,
      "roll_degrees": -0.12,
      "angle_method": "horizontal_fov_degrees",
      "focal_length_px": [1108.5, 1108.5],
      "horizontal_fov_degrees": 60.0,
      "tracked_features": 124,
      "inlier_features": 109,
      "inlier_ratio": 0.879
    },
    "tracks": [
      {
        "track_id": 1,
        "observed_delta_px": [2.7, -0.5],
        "camera_delta_px": [2.1, -0.8],
        "raw_residual_delta_px": [0.6, 0.3],
        "effective_camera_delta_px": [2.5, -0.7],
        "stationary_adjustment_px": [0.0, 0.0],
        "parallax_adjustment_px": [0.4, 0.1],
        "noise_suppression_px": [0.0, 0.0],
        "compensation_method": "affine+aligned_parallax",
        "residual_delta_px": [0.2, 0.2],
        "residual_delta_normalized": [0.00016, 0.00028]
      }
    ]
  }
}
```

Inspect `valid`, `status`, feature counts, and `inlier_ratio` before using a sample.
The complete typed API is in [Motion & Features](../api/signals/motion.md).

## Face-tracking example and CSVs

The runnable [face-tracking example](face-examples.md#track-faces-in-a-video) enables
both bottom-right plots and writes separate camera and face time series:

```bash
python examples/face_tracking/track_faces.py
python examples/face_tracking/track_faces.py \
  --motion-overlay-position bottom_right \
  --track-motion-signal delta \
  --camera-horizontal-fov 68.0 \
  --codec mp4v

# Compare the final adjusted signal against the strict affine residual.
python examples/face_tracking/track_faces.py --strict-affine-compensation \
  --output-dir examples/face_tracking/results/strict_affine
```

Its bundled synthetic clips have no calibration, so the example's default 70°
horizontal field of view is an explicit visualization assumption—not ground truth.
Replace it with the actual value for your camera. The example enables conservative
stationary, aligned-parallax, and detector-noise policies for its two diagnostic clips;
the strict flag disables all three. See the [face-tracking example
README](https://github.com/Multimodal-Sensing-Lab/pysen2sem/tree/main/examples/face_tracking#motion-diagnostic-clips)
for the opposite moving-camera/fixed-camera scenarios and reference measurements.

## H.264 messages in the terminal

OpenCV returns a closed `VideoWriter` when an encoder cannot be initialized instead of
raising an exception. In `output_codec="auto"` mode, PySen2Sem verifies H.264 and
falls back to `mp4v`; FFmpeg may print lines such as `Could not find a valid device`
while that H.264 probe fails. If the later PySen2Sem message says that `mp4v` was
used and the output exists, the run succeeded.

Use `output_codec="mp4v"` to skip that probe and avoid those messages. The face-tracking
example does this by default. Use `output_codec="avc1"` only when an H.264 encoder is
configured in the OpenCV/FFmpeg installation. Source audio is not copied.
