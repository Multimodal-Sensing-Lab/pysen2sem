# PySen2Sem (formerly Physiotrack)

**From sensing to semantics: sensor data about people, turned into information that
intelligent systems can use.**

PySen2Sem, formerly **Physiotrack**, is the open-source framework of the Multimodal Sensing Lab (MMSLab),
University of Oulu. It works as a layer between the sensors and the intelligent system
that uses them: its input is what sensors record about a person, and its output is
interpretable information about the body, the behavior and the state of that person.
The project started as Physiotrack, a toolkit for camera-based physiological and
motion analysis. We changed the name for two reasons. Other tools with names similar to Physiotrack
exist. More importantly, the scope of the framework, which follows our research, is now
broader than physiological tracking.
The camera pipeline is the released core
(see [Scope and direction](#scope-and-direction)).

Today PySen2Sem turns ordinary monocular RGB video into interpretable human-state
signals: person and face **detection**, 2D and 3D **pose**, instance and face-part
**segmentation**, monocular **depth**, **face analysis** (head orientation, face mesh,
expression, gaze, blinks), multi-object **tracking**, **camera motion**, and
physiological / motion **signals** (rPPG heart rate, joint angles, clinical
range-of-motion). Every subsystem works standalone through the same
`.predict()` call, and the [`Video`][pysen2sem.Video] orchestrator wires them into
an end-to-end pipeline.

[![PySen2Sem multi-task inference](images/vr_human_analysis.jpg)](https://youtu.be/DFVYfZCk3t4)

<div class="grid" markdown>

[:octicons-rocket-24: **Get Started**](getting-started/index.md){ .md-button .md-button--primary }
[:material-book-open-variant: **API Reference**](api/index.md){ .md-button }
[:material-package-variant-closed: **Model Zoo**](model-zoo.md){ .md-button }

</div>

---

## Install

```bash
git clone https://github.com/Multimodal-Sensing-Lab/pysen2sem.git
cd pysen2sem
pip install -e .
```

Model weights are **not** bundled — they auto-download from Hugging Face (and
Ultralytics) on first use. See the [Installation guide](getting-started/installation.md)
for PyTorch/CUDA setup and the optional video codec.

## 30-second quickstart

```python
import cv2
import pysen2sem as s2s

frame = cv2.imread("frame.png")

# 1. Detect people
det = s2s.Detection.Person(conf=0.25, device="cpu")
result = det.predict(frame)                 # -> s2s.Result
cv2.imwrite("boxes.png", result.plot())

# 2. Whole-body 2D pose (auto-detects people if no boxes given)
pose = s2s.Pose.Person()
people = pose.predict(frame)
wrist = people[0].keypoints.by_name("left_wrist")
print(wrist.x, wrist.y, wrist.confidence)
```

Every predictor follows the same four-step rhythm — **configure the model →
`predict()` → read structured data → `plot()`**. Learn it once in
[Core Concepts](getting-started/concepts.md).

---

## Capabilities

<div class="grid cards" markdown>

-   :material-crop-free:{ .lg .middle } **Detection**

    ---

    Person, face and VR-scene object boxes with YOLO11 / RT-DETR.

    [:octicons-arrow-right-24: Detection guide](guides/detection.md)

-   :material-run-fast:{ .lg .middle } **Pose (2D)**

    ---

    Top-down 2D keypoints — COCO-17 or WholeBody-133 (ViTPose · Sapiens · YOLO11-Pose).

    [:octicons-arrow-right-24: Pose guide](guides/pose.md)

-   :material-cube-outline:{ .lg .middle } **Pose 3D**

    ---

    Lift 2D keypoints to 3D over time (MotionBERT · DDHPose) and canonicalize viewpoint.

    [:octicons-arrow-right-24: Pose 3D guide](guides/pose3d.md)

-   :material-select-group:{ .lg .middle } **Segmentation**

    ---

    Instance masks, body parts, VR-head and 19-class face parsing (YOLO-Seg · Sapiens · SegFace).

    [:octicons-arrow-right-24: Segmentation guide](guides/segmentation.md)

-   :material-image-filter-hdr:{ .lg .middle } **Depth**

    ---

    Dense monocular relative depth with Depth-Anything-V2 (S / B / L).

    [:octicons-arrow-right-24: Depth guide](guides/depth.md)

-   :material-face-recognition:{ .lg .middle } **Face analysis**

    ---

    Face detection, then per-face stages: head orientation, 478-point face mesh,
    expression, 3D gaze, quality and blinks.

    [:octicons-arrow-right-24: Face guide](guides/face.md)

-   :material-target:{ .lg .middle } **Tracking**

    ---

    Persistent IDs across frames — OC-SORT · ByteTrack · StrongSORT · BoostTrack.

    [:octicons-arrow-right-24: Tracking guide](guides/tracking.md)

-   :material-camera:{ .lg .middle } **Camera motion**

    ---

    Motion of the image background, and tracks with the camera motion removed.

    [:octicons-arrow-right-24: Camera-motion guide](guides/camera-motion.md)

-   :material-movie-play:{ .lg .middle } **Video pipeline**

    ---

    One orchestrator composing any subset of the stages end-to-end.

    [:octicons-arrow-right-24: Video guide](guides/video.md)

-   :material-heart-pulse:{ .lg .middle } **Signals**

    ---

    rPPG heart rate, joint angles and clinical ROM, motion features.

    [:octicons-arrow-right-24: Signals guide](guides/signals.md)

</div>

---

## Scope and direction

PySen2Sem is under active development. It is organized as five stages behind one
interface. This table separates what is released from what we are working on.

--8<-- "README.md:stages"

Everything documented on this site is released and works on monocular RGB video. The
[roadmap](roadmap.md) lists the planned entries one by one, together with the
publications of our group that they come from.

!!! note "Coming from Physiotrack?"
    The Python package is now imported as `pysen2sem`. `import physiotrack` still works
    and shows a deprecation warning, the environment variable `PHYSIOTRACK_HOME` is
    still read, and an existing weight cache is reused, so current scripts run unchanged.

---

## Example outputs

![Full multi-task pipeline overlay](images/full_inference_overlay.png)

*Full pipeline on a single frame: tracked whole-body pose, instance / VR-head
segmentation, live joint-angle and clinical-ROM panels, the ROM skeleton, a
wrist-motion plot, and colorized monocular depth.*

![Contactless rPPG heart-rate overlay](images/rppg_heartrate_overlay.png)

*Contactless rPPG: a single SegFace pass yields the face parsing and skin ROI that
drive the live blood-volume-pulse signal and the derived heart rate.*

![Face analysis stages on one frame of a video](images/face_analysis_video.jpg)

*Face analysis in the `Video` pipeline: for each tracked face, the outline of the
478-point face mesh, the head orientation axes, the 3D gaze direction (yellow arrow) and
the expression category with its score. See the [face guide](guides/face.md).*

![Camera motion separated from head motion in two diagnostic clips](images/camera_vs_head_motion.jpg)

*Who is moving, the head or the camera? Top: the camera moves and the person stays
still. Bottom: the camera is fixed and the head moves. See the
[camera-motion guide](guides/camera-motion.md).*

![Development preview of face dynamics](images/face_dynamics_preview.jpg)

**In development, not part of the released API.** *Face dynamics: for each tracked
face, the preview shows eye opening, blinks, eye closure over time, head pose and
movements of the face, measured without facial landmarks. It describes movements of the
face and does not label emotions.*

The people in these three figures are computer-generated. No real person is shown.

---

!!! info "Inputs & hardware"
    PySen2Sem consumes **monocular RGB** (BGR frames via OpenCV) — video files,
    RTSP streams, live cameras, or single images. Depth is *estimated* monocularly,
    not sensed. Runs on **CPU** (`device="cpu"`) or a **CUDA GPU** (`device=0` /
    `device="cuda"`); GPU acceleration is recommended for real-time use.

!!! quote "Design philosophy"
    **Send meaning, not pixels.** PySen2Sem converts raw sensor data into interpretable
    human-state features so downstream systems reason about *states*, not frames.
    Developed at the Multimodal Sensing Lab (MMSLab), Center for Machine Vision and
    Signal Analysis (CMVS), University of Oulu.

## Where to next

- **New here?** Start with [Installation](getting-started/installation.md) →
  [Quickstart](getting-started/quickstart.md) → [Core Concepts](getting-started/concepts.md).
- **Task guides:** the [Guides](guides/index.md) section teaches each subsystem.
- **Every symbol:** the [API Reference](api/index.md) is generated from source.
- **Weights & presets:** browse the [Model Zoo](model-zoo.md).
- **Measured accuracy:** the [Validation](validation/index.md) pages report the results of each module on public databases.
- **What comes next:** the [Roadmap](roadmap.md).
