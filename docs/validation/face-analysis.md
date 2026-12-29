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
| Blink timing (`detect_blinks`: `onset`, `apex`, `offset`, phases, velocities) | MPEBlink test split for the boundaries, simulated blinks for the rest, [details](#blink-timing-eye-openness-and-reliability-checks) | onset MAE 31 ms and offset MAE 88 ms against the annotated interval at 20 to 30 fps. No reference for the apex, the phases and the velocities |
| Eye openness and PERCLOS (`eye_openness`, `perclos`) | none | not measured, [limits](#eye-openness-and-perclos) |
| Face cut by the border (`FaceQuality` truncation) and head orientation checks (`head_orientation`) | example videos of the project, [details](#faces-cut-by-the-image-border) | head angles more than 10° off: 16 % without the checks, 2 % with them. One synthetic video, not a benchmark |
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

### Blink timing, eye openness and reliability checks

On 29 December 2026 the face signals got four additions: the timing and the
completeness of each blink in `detect_blinks`, the eye openness of a face
(`eye_openness`), PERCLOS (`perclos`), and checks that leave out face readings that
cannot be true (`quality["truncation"]` of `FaceQuality`, and `head_orientation`). The
blink detector itself did not change, and the run of the MPEBlink benchmark gives the
same result as before, number by number.

Only a part of these additions has a reference:

| Addition | Reference | Status |
| --- | --- | --- |
| Onset, offset and duration between frames | annotated blink intervals of MPEBlink | measured |
| Apex, closing and opening time, velocities | none in a public database with ordinary video | simulated blinks, and a check of plausibility |
| Amplitude and partial blinks | none | not measured |
| Eye openness and PERCLOS | none | not measured, one bound and one counterexample |
| Face cut by the image border | one example video with a still head | measured on that video |
| Head turned away, angle jumps | example videos, synthetic series | described |

#### Timing against the annotated blinks

MPEBlink annotates a blink as an interval of frames. The table compares the two pairs
of boundaries that `detect_blinks` returns with that interval, on the 2,885 correct
blinks of the test split that have a timing. The bias is the library minus the
annotation. One frame is 42 ms at the median frame rate of the database.

| Boundaries | Onset, bias / MAE | Offset, bias / MAE | Duration, bias / MAE |
| --- | ---: | ---: | ---: |
| `start`, `end` (frames of the event) | -26 / 36 ms | -25 / 51 ms | +2 / 57 ms |
| `onset`, `offset` (30 % of the dip, between frames) | -13 / 31 ms | -78 / 88 ms | -66 / 84 ms |

The onset between frames is slightly closer to the annotated start. The offset between
frames comes 78 ms before the annotated end, and the duration is 66 ms shorter (median
201 ms against 252 ms). This is a difference of definition. The annotation runs until
the eye is open again, the eye reopens slowly, and the offset is taken where 30 % of
the reopening is still to come. `duration` therefore stays the measure to compare with
annotated blinks, and `closing_time` plus `opening_time` is a narrower width of the
same blink.

Three properties of the eyelid can be checked without a reference. The lid closes
faster than it reopens, and a deeper blink is faster (Evinger et al., 1991).

| | Correct blinks (2,885) | All detected blinks with a timing (4,328 of 4,350) |
| --- | ---: | ---: |
| Closing time, median (quartiles) | 74 ms (59 to 100) | 77 ms (61 to 112) |
| Opening time, median (quartiles) | 116 ms (88 to 155) | 118 ms (86 to 161) |
| Opening longer than closing | 80.8 % | 75.3 % |
| Peak closing velocity above peak opening velocity | 85.6 % | 79.0 % |
| Spearman correlation of depth and closing velocity | 0.53 | 0.56 |

The share of blinks with a longer opening is between 80 and 82 % in each of the four
frame-rate groups of the database. The direction is the expected one. The values
themselves are coarse at these frame rates, as the next section shows: the closing time
is probably 10 to 20 ms too long.

#### Limits of the timing by frame rate

No public database has the apex or the velocity of a blink together with ordinary
video. The limits were therefore measured on simulated blinks with a known timing: a
closing phase of 80 ms and an opening phase of 180 ms, sampled at each frame rate with
a random phase, with noise of 2.7 % of the open-eye level on the EAR, 500 blinks per
row. Two shapes were used, one with raised-cosine phases and one with a slow tail of
the reopening. At 30 % of the dip the true closing time is 50 ms, the true opening time
114 or 91 ms and the true duration 164 or 142 ms. Each range in the table covers the
two shapes.

| Frame rate | Closing time, bias | Opening time, bias | Duration, MAE | Closing velocity, bias | Opening velocity, bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 fps | +25 to +32 ms | -9 to +6 ms | 23 to 31 ms | -42 to -43 % | -31 to -16 % |
| 24 to 25 fps | +11 to +19 ms | -7 to +5 ms | 12 to 16 ms | -25 to -23 % | -15 to -4 % |
| 30 fps | +9 to +15 ms | -6 to +4 ms | 10 to 13 ms | -19 to -17 % | -9 to +1 % |
| 50 to 60 fps | +5 to +12 ms | -6 to +2 ms | 5 to 9 ms | -15 to -8 % | +1 to +8 % |
| 120 fps | +3 to +7 ms | -4 to +1 ms | 4 to 5 ms | -2 to 0 % | +10 to +13 % |
| 240 fps | +2 to +7 ms | -4 to +1 ms | 3 to 4 ms | +1 to +3 % | +14 to +16 % |

- Every simulated blink was found at every frame rate.
- **The closing phase needs 60 frames per second or more.** At 24 to 30 frames per
  second it is one or two frames long, the closing time is read 10 to 20 ms too long
  (20 to 40 % of a closing time of 50 ms), and the peak closing velocity about 20 % too
  low.
- **The order of the two phases survives low frame rates.** The opening is read as the
  longer phase in at least 99.8 % of the blinks from 24 frames per second, and in 83 to
  94 % at 15.
- **The peak opening velocity is read too high at high frame rates**, by 10 to 16 %.
  The peak of a noisy derivative is biased upwards, and the opening is the slow phase.
  With twice the noise the bias reaches 35 % at 240 frames per second, and the mean
  error of the duration at 24 to 30 frames per second grows to 15 to 25 ms.
- The simulation says what the sampling and the noise cost. It does not say how well
  the EAR of a face mesh follows a real eyelid.

The timing is read from the closure with a smoothing of 0.07 s, and without smoothing
under about 50 frames per second. The smoothing of 0.2 s that the detection uses was
tried first and rejected for the timing: it lengthened the closing time by 35 to 43 ms.

#### Eye openness and PERCLOS

`eye_openness` and `perclos` were not compared with a reference measurement of the
eyelid. No database with such a reference was available. The following was measured.

**The scale.** The closed level of a face comes from its own blinks and needs three of
them. In the MPEBlink test split, 255 of the 687 person sequences have three detected
blinks. They hold 80 % of the measured time. The other sequences are short (median
6 s), have no scale, and give `NaN`. In the sequences with a scale the closed level is
15 % of the open level (median EAR 0.055 against 0.362). Of the 4,092 blinks with an
amplitude, 18.9 % are partial (amplitude under 0.75). This share has no reference.

**An upper bound of false closures.** Outside an annotated blink the eye of a person on
film is usually open. In the sequences with a scale, 11.6 % of the frames outside the
annotated blinks (with one frame of margin) have an openness below 0.2. Almost half of
these frames (47 %) belong to periods longer than one second, which are not blinks. The
database does not say whether the eye was closed or the person looked down in them, so
the number is an upper bound.

| Eye width | Sequences | Frames outside blinks that read as closed, pooled | Median of the sequences |
| --- | ---: | ---: | ---: |
| under 15 px | 48 | 9.3 % | 7.8 % |
| 15 to 25 px | 82 | 14.4 % | 11.1 % |
| 25 to 40 px | 55 | 12.9 % | 5.2 % |
| 40 px or more | 70 | 6.8 % | 1.0 % |

PERCLOS of a sequence is almost unrelated to the share of its frames inside annotated
blinks (Spearman correlation 0.09). On this material it is driven by the periods above
and not by the blinks.

**A counterexample.** In the example video of the project with two students at a
table, one face reads a book for a part of the time. Its PERCLOS is 0.44, and the eyes
are open. In the frames that read as closed the gaze estimator gives a median gaze
pitch of 46° downwards, against 10° in the other frames, and the openness follows the
gaze pitch with a Spearman correlation of -0.80. A lowered gaze lowers the eyelid, and
from the front the camera cannot tell it from a closed eye.

!!! warning "Where PERCLOS can be used"
    Use `perclos` for a face that looks towards the camera, with eyes of about 40
    pixels or more, and check the gaze or the head pitch of the frames that read as
    closed. On unconstrained video the result is dominated by lowered gazes.

#### Faces cut by the image border

`FaceQuality` reports `truncation`, the share of the square face window (1.25 times the
longer side of the face box) that lies outside the frame. One example video of the
project allows a measurement: the head is still, the camera moves, and the face of
about 300 pixels leaves the frame in part. The head angles of the whole face are the
reference for the same face when it is cut. An error is the largest of the three
differences in yaw, pitch and roll.

| Face | Samples | Median error | More than 10° off | Largest error |
| --- | ---: | ---: | ---: | ---: |
| Whole (truncation 0) | 173 | 0.9° | 0 | 9.3° |
| Truncation up to 0.15 | 17 | 1.9° | 4 (24 %) | 22.0° |
| Truncation above 0.15 | 50 | 11.4° | 35 (70 %) | 84.0° |

| `head_orientation` on the same video | Samples kept | More than 10° off | Largest error |
| --- | ---: | ---: | ---: |
| No check | 240 | 39 (16.2 %) | 84.0° |
| Turn and jump checks | 239 | 38 (15.9 %) | 76.9° |
| All checks, with `max_truncation=0.15` (default) | 190 | 4 (2.1 %) | 22.0° |

- The limit of 0.15 removes most of the wrong angles and not all of them. Four of the
  17 samples under the limit are 10 to 22° off. `max_truncation=0` keeps only whole
  faces.
- On this video the truncation check does the work. The turn and the jump check remove
  one sample.
- The effect of a cut face on the eye aspect ratio could not be measured on this
  video. `eye_openness` and `perclos` apply the same limit as a precaution.
- The video is synthetic and holds one face. It is not a benchmark.

#### Head orientation of small faces

`FaceOrientation` covers the full circle and returns the yaw within -90 to 90°. A head
that the model reads as seen from behind therefore has a pitch and a roll near 180°.
For a detected face that reading is wrong. In the three example videos (1,568 face
samples with an orientation, 259 of them cut):

| Faces | Samples | Read as turned away (turn above 90°) |
| --- | ---: | ---: |
| Whole, 18 to 47 px high (3 samples of 80 px) | 513 | 100 % |
| Whole, 160 to 307 px high | 796 | 0 % |
| Cut (truncation above 0.15) | 259 | 63 % |

`head_orientation` drops these samples. In the example video with a head that turns
from the front to a yaw of 64°, with steps of up to 13° between two frames, it drops
none of the 240 samples.

The validation on AFLW above (MAE 12.9°) used faces of benchmark size. These numbers
say that the model cannot be used on faces under about 50 pixels in these videos. The
smallest usable size was not measured on a database.

#### What is tested only on synthetic series

The jump check of `head_orientation` (a sample more than 35° away from the median of
its neighbours within 0.3 s), `amplitude`, `partial` and the option
`include_blinks=False` of `perclos` are covered by the test suite on synthetic series.
Their benefit on real video is not shown.

#### Manifest of the runs

```yaml
date: 2026-12-29
blink_timing:
  dataset: MPEBlink 2.0, test split, 687 person sequences
  signal: the cached EAR series of the run of 2026-12-22 (same detector, same settings)
  detector: detect_blinks, method adaptive, min_depth 0.35
  matching: one to one, temporal IoU >= 0.5, 2,888 correct blinks, 2,885 with a timing
simulation:
  shapes: raised cosine, smooth step with a stretched exponential reopening
  blink: closing 80 ms, opening 180 ms, depth 0.65 of an open EAR of 0.30
  noise: standard deviation 0.008 and 0.015 EAR
  frame_rates: [15, 24, 25, 30, 50, 60, 120, 240]
  blinks_per_setting: 500
example_videos:
  files: examples/face_tracking/data/*.mp4 (synthetic, see MEDIA.yml)
  stages: Face, FaceLandmarks, FaceOrientation, FaceQuality, GazeEstimator for the counterexample
references:
  - Evinger, Manning and Sibony, Eyelid movements. Mechanisms and normal data, Investigative Ophthalmology and Visual Science 32(2), 1991
  - Wierwille et al., Research on vehicle-based driver status/performance monitoring, report DOT HS 808 247, 1994
  - Dinges and Grace, PERCLOS, a valid psychophysiological measure of alertness as assessed by psychomotor vigilance, report FHWA-MCRT-98-006, 1998
```
