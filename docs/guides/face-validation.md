# Face Detection & Tracking Validation

A runnable example and a scientific validation answer different questions. The
bundled synthetic media demonstrates that the pipeline runs and makes qualitative
errors visible. A validation requires fixed annotated data, a declared split and
protocol, reproducible thresholds, and metrics computed against ground truth.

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
with the protocol and manifest described above. The library's defaults are the settings
those evaluations used. The numbers describe that validation run; re-run the protocol
on your own data before relying on them.

| Component | Benchmark and protocol | Result |
| --- | --- | --- |
| Face detection (`Face`, `m_face`) | WIDER FACE validation, official easy / medium / hard | AP 0.959 / 0.949 / 0.872 |
| Head orientation (`FaceOrientation`, 1.2x square crop) | AFLW, ground-truth face boxes, \|angles\| < 90° | overall MAE 12.9° (yaw 11.1°, pitch 13.7°, roll 13.8°) |
| Face mesh (`FaceLandmarks`, 20 %-padded boxes) | 300-W, 51-point inter-ocular NME | NME 4.65 %, 98 % detected |
| Blinks (`detect_blinks`, EAR 0.22, 3 frames) | MPEBlink test split, event temporal IoU ≥ 0.5 | precision 0.32, recall 0.26, F1 0.29; mean duration error 0.10 s |
| Blinks (`detect_blinks`, `method="adaptive"`) | same split and protocol, [re-run with the library](#blink-detection-two-methods-on-the-same-protocol) | precision 0.66, recall 0.38, F1 0.49, mean duration error 0.06 s |
| Mouth openness (`mouth_aspect_ratio`) | FELT reference for RAVDESS speech clips | Pearson r 0.93, MAE 0.033 |
| Mouth movement (`mouth_movement`) | FELT / RAVDESS speech, paired frames | Pearson r 0.83, MAE 0.012 per frame |
| Gaze (`GazeEstimator`, ETH-XGaze) | MPIIFaceGaze, all 37,667 samples | mean angular error 8.2° (median 7.7°) |
| Face regions (`FaceRegions` / SegFace) | CelebAMask-HQ | pixel accuracy 0.956, mIoU 0.815 |
| Face tracking (`Face` + OC-SORT) | ECCV 2016 face tracking videos | recall 91 %, precision 72 %, MOTA 53 % |

The blink results show the limits of a fixed EAR threshold on unconstrained video:
treat blink counts from non-frontal or low-resolution faces as indicative only.

### Blink detection: two methods on the same protocol

`detect_blinks` has two methods that read the same eye aspect ratio. The threshold rule
is the one validated in the thesis. The adaptive method reads a blink as a short dip
below the open-eye level of the same face (see
[Face signals](signals.md#face-signals)). Both were scored on MPEBlink 2.0 with the
thesis protocol: every annotated person is initialized with the ground-truth face box,
the mesh comes from `FaceLandmarks`, and a detected blink is correct when it overlaps an
annotated blink with a temporal IoU of at least 0.5, one to one.

| Split | Method | Precision | Recall | F1 | Duration error | Blink-rate error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation (169 videos, 1,871 blinks) | threshold, 0.22 and 3 frames | 0.257 | 0.259 | 0.258 | 0.090 s | 10.7 / min |
| Validation | adaptive, `min_depth=0.35` | 0.639 | 0.460 | 0.535 | 0.056 s | 6.8 / min |
| Test (212 videos, 7,564 blinks) | threshold, 0.22 and 3 frames | 0.324 | 0.255 | 0.285 | 0.105 s | 10.5 / min |
| Test | adaptive, `min_depth=0.35` | 0.664 | 0.382 | 0.485 | 0.057 s | 7.7 / min |

This run used the released library on 22 December 2026. For the threshold rule it
reproduces the thesis result (F1 0.285 here, 0.286 in the thesis). The settings of the
adaptive method were chosen on the validation split only. Six settings of the method
were scored on the test split while it was developed, with F1 between 0.48 and 0.50.

The numbers also show what the adaptive method does not solve:

- **Recall stays low.** It finds 38 % of the annotated blinks. For 12 % of the blinks
  the face mesh is missing on more than half of their frames, so no method that reads
  the mesh can find them.
- **Small faces are harder.** The table below groups the test sequences by the width of
  the eye in the image. The adaptive method is better in every group, and both methods
  lose accuracy as the eye gets smaller.
- **The frame rates are low.** The videos have 20 to 30 frames per second, so a typical
  blink covers about six frames. The method is defined in seconds, and it was not
  validated at 60 frames per second or more.
- **A closure longer than 0.4 s is not a blink** for the adaptive method.

| Eye width in the image | Sequences | Blinks | F1 threshold | F1 adaptive | Precision / recall adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| under 15 px | 166 | 1,531 | 0.21 | 0.37 | 0.54 / 0.28 |
| 15 to 25 px | 226 | 3,255 | 0.27 | 0.44 | 0.60 / 0.34 |
| 25 to 40 px | 139 | 1,300 | 0.34 | 0.53 | 0.73 / 0.42 |
| 40 px or more | 118 | 1,448 | 0.35 | 0.66 | 0.83 / 0.55 |

The 38 test sequences in which the mesh was never found (30 blinks) are not in this
table. Of the 687 test sequences, the adaptive method found more correct blinks in 230,
the threshold rule in 76, and both the same number in 381.

The threshold rule stays the default, so existing results do not change.

