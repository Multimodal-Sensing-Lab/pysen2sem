# Face tracking example

This example detects faces in each video frame with [`pysen2sem.Face`](../../docs/guides/face.md),
associates the boxes over time with a [`pysen2sem.Tracker`](../../docs/guides/tracking.md),
and runs both through the core [`pysen2sem.Video`](../../docs/guides/video.md)
pipeline — the same composition pattern as `examples/pose_video.py` and
`examples/tracker_aided_pose_video.py`. The annotated video shows face boxes,
temporary track IDs, trails, and a temporal plot of face-centre motion after the
dominant background camera motion has been removed. A second temporal panel shows the
background X/Y displacement in pixels and equivalent camera yaw/pitch/roll angles.
Both panels are stacked in the bottom-right corner by default.

From the repository root:

```bash
python examples/face_tracking/track_faces.py
```

For a CUDA run or a different video:

```bash
python examples/face_tracking/track_faces.py --device cuda
python examples/face_tracking/track_faces.py --input path/to/video.mp4 --device cuda
python examples/face_tracking/track_faces.py --motion-track-id 1 --motion-track-id 4
python examples/face_tracking/track_faces.py --motion-overlay-position bottom_right
python examples/face_tracking/track_faces.py --track-motion-signal cumulative
python examples/face_tracking/track_faces.py --camera-horizontal-fov 68
python examples/face_tracking/track_faces.py --strict-affine-compensation \
  --output-dir examples/face_tracking/results/strict_affine
```

Add `--show` only in a desktop session; all outputs are saved whether or not a GUI
window is shown. Use `--no-motion-overlay` to retain the CSV/JSON motion analysis
without rendering either temporal panel. `--camera-horizontal-fov` should be the
actual field of view of your camera; the bundled synthetic videos default to an explicit
70° visualization assumption. The default output is
`examples/face_tracking/results/`:

```text
results/
├── students_face_tracking_tracked_motion.mp4
├── students_face_tracking_motion_result.json
├── students_face_tracking_tracks.csv
├── students_face_tracking_camera_motion.csv
└── students_face_tracking_face_motion.csv
```

The JSON file is the pipeline's serialized `VideoResults`: one record per frame with
`frame_id`, `timestamp`, and the tracked `instances` (each carrying `box`,
`confidence`, `cls`, and a persistent `id`). The CSV has one row per active track
per frame, which is convenient for trajectory analysis. The example requests the
widely available `mp4v` encoder directly, avoiding a noisy failed H.264 probe on
machines without an H.264 backend. Use `--codec avc1` to request H.264 or
`--codec auto` to try H.264 and then fall back. Source audio is not copied.

## Separating camera and face motion

[`CameraMotionEstimator`](../../docs/api/signals/motion.md) follows sparse background
features with pyramidal optical flow. Face boxes (including detections not yet confirmed
as tracks) are masked out, and RANSAC fits a partial-affine transform from the previous
frame to the current frame. This captures apparent image translation, in-plane roll,
and uniform zoom.

For a tracked face centre $p$, the analyzer records:

```text
observed delta = current centre - previous centre
camera delta   = affine(previous centre) - previous centre
raw residual   = observed delta - camera delta
```

A single affine transform cannot explain depth parallax: under camera translation, a
near face can move farther than the distant classroom background. The runnable example
therefore enables three conservative, separately recorded adjustments:

1. a reliable background transform below 1 px/frame, 0.05° rotation, and 0.001 scale
   change is classified as `stationary` and replaced by exact identity;
2. during strong translation-dominant camera motion, the part of a foreground residual
   aligned with the background direction can be attributed to parallax; and
3. final residuals at or below 0.75 px/frame are treated as detector/noise jitter.

The core library leaves all three adjustments disabled by default. The example enables
conservative values tuned for its diagnostic clips and exports the pre-gate affine fit,
raw affine residual, stationary adjustment, effective camera component, parallax
adjustment, noise suppression, and final residual independently.
Run with `--strict-affine-compensation` to turn off all three and make the final signal
equal the raw affine residual.

> **The foreground adjustment is a heuristic.** Monocular video cannot distinguish
> depth parallax from genuine subject motion that happens in the same direction as the
> camera. The aligned-parallax gate can therefore remove some real motion. It does not
> estimate depth or 3-D pose; use the raw fields and strict mode whenever that ambiguity
> matters.

The tracked-face overlay defaults to final per-frame residual ΔX as a percentage of
image width and ΔY as a percentage of image height. This shows motion returning to zero
instead of integrating small estimation errors into apparent drift. Pass
`--track-motion-signal cumulative` to plot the adjusted trajectory instead. The
separate camera overlay plots per-frame background `dx`/`dy` in pixels and the
equivalent yaw/pitch/roll angles described below. CSV/JSON always retain both normalized
per-frame and cumulative residuals. They also include
`residual_log_scale`: face-box size change after removing global affine zoom, which is
a rough image cue for movement toward/away from the camera.

### Motion signal outputs

| Output | One row per | Main fields |
| --- | --- | --- |
| `*_camera_motion.csv` | processed frame | validity/status, effective and pre-stationary-fit background motion, equivalent yaw/pitch/roll, calibration metadata, and feature/RANSAC-inlier counts |
| `*_face_motion.csv` | active tracked face per frame | observed and affine-camera X/Y; raw affine residual; stationary, parallax and noise adjustments; effective camera; method; final normalized/cumulative residual, speed, and log-scale change |
| `*_motion_result.json` | processed frame | the normal tracked `instances` plus the same information under `motion.camera` and `motion.tracks` |

The first frame has status `initializing`, and a row can have blank residual fields when
background estimation is unreliable or a track was absent in the immediately preceding
processed frame. Do not replace those blanks with zeros: zero means measured stationary
motion, while blank means unavailable.

### Pixel motion and equivalent camera angles

`dx_px` and `dy_px` are the apparent displacement of the background at the image
centre (positive right and down). `rotation_degrees` is apparent background image
rotation and `scale` is global affine expansion/contraction.

Yaw and pitch cannot be obtained from pixels in degrees without camera intrinsics. The
example derives a focal length from `--camera-horizontal-fov` and reports the pure
camera rotation that would create the observed centre displacement. Positive yaw means
camera-right, positive pitch camera-up, and `roll_degrees` is opposite the apparent
background image rotation. The CSV and JSON preserve `angle_method`, the effective
`focal_length_px`, and the supplied field of view.

The bundled videos' default 70° field of view is an **assumption**, because their source
camera is synthetic and uncalibrated. Camera translation and parallax can produce the
same image displacement, so these are equivalent visualization angles—not recovered
3-D pose. This remains **2-D camera compensation**, not camera calibration, visual
odometry, or true 3-D head motion. Residual detector jitter, facial non-rigidity,
rolling shutter, perspective/parallax, and depth changes can remain. Use calibrated
visual odometry/SLAM, an IMU, multi-view geometry, or depth methods when physical pose
or displacement is required.

## Motion-diagnostic clips

The two additional clips make the opposite failure cases easy to inspect:

```bash
# Intended static person, moving camera/background.
python examples/face_tracking/track_faces.py --model n_face \
  --input examples/face_tracking/data/static_person_camera_moved.mp4

# Intended fixed camera/background, deliberate head motion.
python examples/face_tracking/track_faces.py --model n_face \
  --input examples/face_tracking/data/static_camera_person_head_motion.mp4
```

In the first clip the prompt-intended camera path moves horizontally, vertically, and
diagonally while the central person remains still except for blinking. The second keeps
the classroom/camera fixed while the central person moves the head around pitch, yaw,
and roll. See [`data/README.md`](data/README.md) for the detailed sequence, checksums,
and provenance.

As a reproducible qualitative regression check, a CPU run with the `n_face` model over
all 240 frames produced the following image-plane measurements:

| Clip / signal | Strict affine | Revised example |
| --- | ---: | ---: |
| Moving camera: mean face-centre residual | 2.26 px/frame | 0.48 px/frame |
| Moving camera: 90th-percentile face-centre residual | 6.65 px/frame | 1.18 px/frame |
| Fixed camera: mean reported camera displacement | 0.30 px/frame | 0.02 px/frame |
| Fixed camera: mean retained head/face residual | 2.14 px/frame | 2.05 px/frame |

The revised fixed-camera run classified 234 of 239 fitted intervals as stationary.
These values depend on the detector/tracker version and are not accuracy metrics: the
clips contain prompt intent but no measured camera path, depth, head pose, or frame-level
annotations. In particular, generated-video shimmer and imperfect foreground/background
geometry can create real pixel motion that contradicts the intended scenario.

See the [camera-motion guide](../../docs/guides/camera-motion.md) for equations,
sign conventions, configuration, and troubleshooting, and the
[documentation walkthrough](../../docs/guides/face-examples.md) for the complete
face-example workflow.

## Tracking is not recognition

An integer ID means that the tracker associated a sequence of boxes in this one
video. It is not a person's name or biometric identity, and it can change after an
occlusion or exit/re-entry. The bundled synthetic clips have no ground-truth tracks;
inspect them qualitatively, but do not report their IDs as an accuracy benchmark.

## Example Assets & Licensing

The three videos in [`data/`](data/) are synthetic Google Gemini assets. The original
multi-person clip was generated on **August 13, 2026**; the contributor confirms that
its people and scene imagery was created using **Nano Banana 2** (**Gemini 3.1 Flash
Image**). Nano Banana 2 is an image-generation model, so the unrecorded animation model
is not attributed to it. Exact model/date details for the two newer diagnostic clips
were not recorded and are not inferred.

- **Purpose:** PySen2Sem includes the clips for open scientific research, software
  evaluation, testing, and documentation. It is not a real-person or biometric
  dataset.
- **Asset licence:** The contributor dedicates any copyright and related rights they
  hold in the media files under
  [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/). CC0
  permits commercial as well as non-commercial reuse. “Research” describes the
  purpose of this example, not an additional use restriction. The example code and
  documentation remain under the repository's
  [GPL-3.0-or-later licence](../../LICENSE).
- **Google output terms:** Google's
  [Terms of Service](https://policies.google.com/terms) state that Google does not
  claim ownership of original content generated by applicable services. That
  statement is distinct from the contributor's CC0 dedication above.
- **Privacy and ethics:** Every face, personal trait, and individual feature in the
  clips is computer-generated and does not depict a real living person. Any
  resemblance to an actual person is coincidental.
- **Digital provenance:** The repository preserves the contributor-supplied MP4s
  byte-for-byte, including their Google encoder metadata and any embedded **SynthID**,
  if present. SynthID is an invisible watermark rather than an ordinary metadata
  field; its presence in these clips has not been independently checked with Google's
  [Gemini verification tool](https://support.google.com/gemini/answer/16722517).

See [`data/MEDIA.yml`](data/MEDIA.yml) for checksums and machine-readable
provenance.
