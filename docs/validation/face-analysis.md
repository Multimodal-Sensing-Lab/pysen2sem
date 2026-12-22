# Face Detection & Tracking Validation

A runnable example and a scientific validation answer different questions. The
bundled synthetic media demonstrates that the pipeline runs and makes qualitative
errors visible. A validation requires fixed annotated data, a declared split and
protocol, reproducible thresholds, and metrics computed against ground truth. This page
is part of the [validation of the framework](index.md).

```mermaid
flowchart LR
    A["Bundled or consented media"] --> B["Didactic example<br/>Does the pipeline run?"]
    C["Fixed labelled benchmark"] --> D["Scientific validation<br/>How accurate is it?"]
    B -. "not an accuracy claim" .-> D
```

## Recommended datasets

Always review the current licence and access terms at the official source before
downloading, using, or redistributing a dataset.

| Dataset | Appropriate PySen2Sem use | Important distinction |
| --- | --- | --- |
| [WIDER FACE](https://shuoyang1213.me/WIDERFACE/) | primary face-box precision/recall and AP on the official easy, medium and hard validation subsets | face boxes; keep the official split and evaluation protocol |
| [FDDB](https://vis-www.cs.umass.edu/fddb/) | secondary unconstrained face-detection check | annotations are ellipses, so document the official rectangle conversion/evaluation protocol |
| [ChokePoint](https://arma.sourceforge.net/chokepoint/) | qualitative face detection/tracking across surveillance video sequences | most sequences show one subject at a time; its published baseline protocol is for verification, so define a separate tracking protocol and retain its non-commercial terms/citation |
| [Head Tracking 21 / CroHD](https://motchallenge.net/data/Head_Tracking_21/) | severe multi-object **head** tracking stress test | head boxes are not facial-region boxes; turned-away heads can legitimately be missed by a face detector |
| [CrowdHuman](https://www.crowdhuman.org/) | crowded person/head detection with `Detection.Person` | head and person annotations are not face annotations |
| [COCO](https://cocodataset.org/#download) | standard person detection using the person category | COCO has no face-box annotations |

Face, head, and person boxes use different annotation definitions. Do not score one
as another or compare their metrics without stating the conversion and its limits.

## Suggested progression

| Scene or question | First qualitative input | Later scientific input |
| --- | --- | --- |
| large/selfie faces | bundled synthetic selfie or consented local photo | WIDER FACE easy/medium subsets |
| many small faces | bundled crowd scene | WIDER FACE hard/crowd events |
| moving faces and ID stability | bundled synthetic clip or a short consented recording | ChokePoint with a separately documented tracking protocol, or another annotated face-tracking benchmark |
| many visible heads | a consented room recording | HT21/CroHD, explicitly labelled as head tracking |
| person rather than face detection | a consented group scene | COCO person or CrowdHuman person annotations |

## Recording local demonstration media

For a short local face-tracking demonstration, obtain informed consent and avoid
unrelated bystanders. Record 10–20 seconds at a known resolution and frame rate,
begin with visible frontal faces, include one crossing or brief occlusion, and record
lighting, distance, consent status, and exclusions in a manifest. Keep identifiable
research media outside the Git repository unless its redistribution is explicitly
authorized.

## Reproducibility manifest

Store at least the following beside every validation result:

```yaml
dataset: WIDER_FACE
version_or_download_date: YYYY-MM-DD
official_url: https://shuoyang1213.me/WIDERFACE/
license_checked: true
local_root: /external/data/path
split: validation
sample_selection: all
excluded_samples: []
ground_truth_format: xyxy_face_boxes
prediction_model: yolov11m-face.pt
pysen2sem_commit: <git-sha>
confidence_threshold: 0.25
nms_iou_threshold: 0.45
device: cuda
```

For tracking, also record the tracker backend and all non-default association,
age/buffer, and initialization thresholds. Temporary IDs should be evaluated with a
declared multi-object tracking metric—not visually relabelled after the run.

## Reporting checklist

- State whether the input is a demonstration sample or a labelled benchmark.
- Name the model weights, PySen2Sem commit, device, software versions and image
  size.
- Record confidence/NMS thresholds and any excluded samples.
- Use the benchmark's official split and protocol where one exists.
- Report uncertainty or variation where appropriate; do not infer demographic
  fairness from a few curated scenes.
- Keep face detection, head detection, person detection, tracking, and recognition
  claims separate. PySen2Sem's face-tracking example performs no recognition.

## Results of the project validation

The face-analysis components were validated in a master's thesis on public benchmarks
with the protocol and manifest described above. The thesis implementation and its
evaluation scripts are kept on the branch `thesis/face-analysis-v2` of the repository,
as the record of that work. The numbers describe a validation run. Re-run the protocol
on your own data before relying on them.

### How the defaults are chosen

A function of the library can offer more than one method for the same measure. Each
method is validated on the same benchmark with the same protocol, and all results are
reported on this page. **The default is the method with the best result.** The other
validated methods stay available by name, so that earlier results can be reproduced
and the methods can be compared.

So far this applies to blink detection. The adaptive method is the default of
`detect_blinks`, `blink_rate` and `face_window_summary` because it scored better than
the threshold rule of the thesis, which is kept as `method="threshold"`. For the other
components the defaults are the settings of the thesis validation.

| Component | Benchmark and protocol | Result |
| --- | --- | --- |
| Face detection (`Face`, `m_face`) | WIDER FACE validation, official easy / medium / hard | AP 0.959 / 0.949 / 0.872 |
| Head orientation (`FaceOrientation`, 1.2x square crop) | AFLW, ground-truth face boxes, \|angles\| < 90° | overall MAE 12.9° (yaw 11.1°, pitch 13.7°, roll 13.8°) |
| Face mesh (`FaceLandmarks`, 20 %-padded boxes) | 300-W, 51-point inter-ocular NME | NME 4.65 %, 98 % detected |
| Blinks (`detect_blinks`, default `method="adaptive"`) | MPEBlink test split, event temporal IoU ≥ 0.5, [run with the library](#blink-detection-two-methods-on-the-same-protocol) | precision 0.66, recall 0.38, F1 0.49; mean duration error 0.06 s |
| Blinks (`detect_blinks`, `method="threshold"`, EAR 0.22, 3 frames) | same split and protocol, thesis validation | precision 0.32, recall 0.26, F1 0.29; mean duration error 0.10 s |
| Mouth openness (`mouth_aspect_ratio`) | FELT reference for RAVDESS speech clips | Pearson r 0.93, MAE 0.033 |
| Mouth movement (`mouth_movement`) | FELT / RAVDESS speech, paired frames | Pearson r 0.83, MAE 0.012 per frame |
| Gaze (`GazeEstimator`, ETH-XGaze) | MPIIFaceGaze, all 37,667 samples | mean angular error 8.2° (median 7.7°) |
| Face regions (`FaceRegions` / SegFace) | CelebAMask-HQ | pixel accuracy 0.956, mIoU 0.815 |
| Face tracking (`Face` + OC-SORT) | ECCV 2016 face tracking videos | recall 91 %, precision 72 %, MOTA 53 % |


Treat blink counts from non-frontal or low-resolution faces as indicative only, with
either method. The [breakdown by eye size](#where-both-methods-are-weak) shows how the
result falls on small faces.

### Blink detection: two methods on the same protocol

`detect_blinks` has two methods. Both read the same signal, the eye aspect ratio (EAR,
Soukupová & Čech, CVWW 2016) of the face mesh, averaged over the two eyes.

| | `method="adaptive"` (default) | `method="threshold"` |
| --- | --- | --- |
| A blink is | a short dip of the EAR below the open-eye level of the same face | a run of frames with the EAR below a fixed value |
| Reference level | running 70 % quantile of the EAR of the face over 1 s | none, the same value for every face |
| Settings | `min_depth=0.35` (fraction of the open-eye level) | `threshold=0.22`, `min_closed_frames=3` |
| Duration of a blink | 0.1 to 0.4 s, in seconds | at least 3 frames, in frames |
| Origin | added on 22 December 2026 | thesis validation |
| Settings chosen on | MPEBlink validation split | MPEBlink validation split |

```python
blinks = s2s.signals.detect_blinks(results, detection_id=1)                        # adaptive
reference = s2s.signals.detect_blinks(results, detection_id=1, method="threshold")  # thesis rule
```

Each method has its own settings. A setting of the other method is rejected with an
error, so a call written for the threshold rule (`threshold=...` without
`method="threshold"`) does not silently run the adaptive method. Before the adaptive
method was added, the threshold rule was the only one, so earlier calls ran it.

#### Protocol

Both methods were scored on MPEBlink 2.0 (Zeng et al., CVPR 2023) with the protocol of
the thesis:

1. Every annotated person is processed alone, with the ground-truth face box of each
   frame.
2. `FaceLandmarks` gives the face mesh, and the EAR is the mean of the two eyes. A frame
   without a mesh is a gap.
3. The blink method turns the EAR series into events. An event is an interval of
   frames.
4. Detected and annotated events are matched one to one. A detected blink is correct
   when its temporal IoU with an annotated blink is at least 0.5.
5. Precision, recall and F1 are computed over all person sequences together.

The settings of both methods were chosen on the validation split. The test split gives
the reported result.

#### Results

| Split | Method | Precision | Recall | F1 | Duration error | Blink-rate error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation (169 videos, 1,871 blinks) | adaptive, `min_depth=0.35` | 0.639 | 0.460 | 0.535 | 0.056 s | 6.8 / min |
| Validation | threshold, 0.22 and 3 frames | 0.257 | 0.259 | 0.258 | 0.090 s | 10.7 / min |
| Test (212 videos, 7,564 blinks) | adaptive, `min_depth=0.35` | 0.664 | 0.382 | 0.485 | 0.057 s | 7.7 / min |
| Test | threshold, 0.22 and 3 frames | 0.324 | 0.255 | 0.285 | 0.105 s | 10.5 / min |

The duration error is the mean absolute difference between the duration of a correct
blink and its annotation. The blink-rate error is the mean absolute difference of
blinks per minute over the person sequences.

Both rows of each split come from one run of the released library on 22 December 2026,
on 495,858 face samples of the test split, of which 80.4 % have a mesh. For the
threshold rule this run reproduces the thesis result (F1 0.285 here, 0.286 in the
thesis, on the same number of face samples), which confirms that the library and the
thesis implementation agree.

Of the 687 person sequences of the test split, the adaptive method found more correct
blinks in 230, the threshold rule in 76, and both the same number in 381.

#### How the adaptive settings were chosen

All settings were chosen on the validation split. The search covered 3,072
combinations of the depth and the boundary of a dip, the window and the quantile of the
open-eye level, the smoothing and the shortest duration. The result changes little
around the best one: 50 combinations are within 0.01 F1 of it. The longest duration and
the rule that the eye must reopen were then added one at a time, each checked on the
validation split. The rule that the eye must reopen raised precision from 0.535 to
0.639 and lowered recall from 0.490 to 0.460.

The test split was not used to choose a setting. Six settings of the method were
scored on it while the method was developed, with F1 between 0.48 and 0.50, and the
final setting is not the highest of the six.

One other eye signal was tried with the same detector, the blink blendshapes of the
MediaPipe face landmarker. On the validation split it reached an F1 of 0.54 against
0.53 for the EAR, each with its best depth setting. The difference is too small to
justify a second signal, so the library keeps the EAR.

#### Where both methods are weak

- **Recall stays low.** The adaptive method finds 38 % of the annotated blinks. Its
  gain over the threshold rule is larger in precision (0.66 against 0.32) than in
  recall (0.38 against 0.26). For 12 % of the blinks the face mesh is missing on more
  than half of their frames, so no method that reads the mesh can find them.
- **Small faces are harder.** The adaptive method is better in every group of eye
  size, and both methods lose accuracy as the eye gets smaller.
- **The frame rates are low.** The videos have 20 to 30 frames per second, so a typical
  blink covers about six frames. The adaptive method is defined in seconds, and it was
  not validated at 60 frames per second or more.
- **A closure longer than 0.4 s is not a blink** for the adaptive method. The
  threshold rule counts it as one blink when the eye reopens.

Test split by the width of the eye in the image (median of the person sequence):

| Eye width | Sequences | Blinks | F1 threshold | F1 adaptive | Precision / recall adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| under 15 px | 166 | 1,531 | 0.21 | 0.37 | 0.54 / 0.28 |
| 15 to 25 px | 226 | 3,255 | 0.27 | 0.44 | 0.60 / 0.34 |
| 25 to 40 px | 139 | 1,300 | 0.34 | 0.53 | 0.73 / 0.42 |
| 40 px or more | 118 | 1,448 | 0.35 | 0.66 | 0.83 / 0.55 |

The 38 test sequences in which the mesh was never found (30 blinks) are not in this
table.

Test split by the frame rate of the video:

| Frame rate | Sequences | Blinks | F1 threshold | F1 adaptive |
| --- | ---: | ---: | ---: | ---: |
| under 23 fps | 26 | 2,416 | 0.28 | 0.45 |
| 23 to 24.5 fps | 466 | 2,282 | 0.33 | 0.59 |
| 24.5 to 26 fps | 151 | 674 | 0.29 | 0.57 |
| 26 to 31 fps | 44 | 2,192 | 0.23 | 0.37 |

The 44 sequences at about 30 frames per second have the lowest result with both
methods. The cause was not studied.

#### Manifest of the run

```yaml
dataset: MPEBlink 2.0
reference: Zeng et al., Real-Time Multi-Person Eyeblink Detection in the Wild for Untrimmed Video, CVPR 2023
official_url: https://github.com/wenzhengzeng/MPEblink
splits: validation (169 videos) for the settings, test (212 videos) for the result
sample_selection: all annotated persons, 687 person sequences in the test split
excluded_samples: []
ground_truth_format: blink intervals in frames, face box per person per frame
face_box: ground truth, clipped to the image
prediction_model: FaceLandmarks (MediaPipe face landmarker, mediapipe 1.4.0)
signal: mean eye aspect ratio of the two eyes
methods:
  adaptive: {min_depth: 0.35}
  threshold: {threshold: 0.22, min_closed_frames: 3}
matching: one to one, temporal IoU >= 0.5
pysen2sem_commit: 80f7412
date: 2026-12-22
```
