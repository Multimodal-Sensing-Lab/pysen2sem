# Validation

This section reports the measured performance of the modules of the framework on public
databases. Each module has one page with the same parts: the databases, the protocol,
the metrics, the results of every method on every database, the limitations, and what
is needed to repeat the run.

A runnable example shows that a module works. A validation says how accurate it is, on
which data, and where it fails. Both are needed, and they are kept apart in this
documentation.

## Rules of the validation pages

1. **Public data with a reference.** The numbers come from public databases with ground
   truth, which are named with their publication. The databases are not part of the
   repository.
2. **One stated protocol for all methods of a module.** The page states the region, the
   windows, the filters, the reference and the metrics, so that two methods differ only
   in the method.
3. **Measured with the released library.** The numbers come from the functions that the
   user calls, with their default settings, and the page names them.
4. **A floor.** Where it is possible, a trivial estimate is scored with the same
   protocol. A method that is not clearly better than the floor does not measure the
   quantity.
5. **Weak results next to strong ones.** A page reports the conditions in which a
   module fails with the same detail as the conditions in which it works.
6. **The default is the best validated method.** When a function offers several
   methods, the default is the method with the best result in its validation. The other
   validated methods stay available by name.

The numbers describe the databases on which they were measured. Run the protocol on
your own data before you rely on a module in a new setting.

## Status by module

Three kinds of status appear in the table. **Measured** means that the number comes
from a run of this project with a stated protocol. **Published** means that the model
comes from a publication of the laboratory, and that its accuracy was not measured
again with the released library. **Not measured** means that this project has no
number yet.

### Face

| Module | Database | Metric | Result | Status |
| --- | --- | --- | --- | --- |
| Face detection (`Face`) | WIDER FACE, validation set | AP, easy / medium / hard | 0.959 / 0.949 / 0.872 | Measured |
| Face mesh (`FaceLandmarks`) | 300-W | Inter-ocular NME, 51 points | 4.65 %, 98 % detected | Measured |
| Head orientation (`FaceOrientation`) | AFLW | MAE of the three angles | 12.9° | Measured |
| Gaze (`GazeEstimator`) | MPIIFaceGaze | Mean angular error | 8.2° | Measured |
| Blinks (`detect_blinks`) | MPEBlink, test split | F1 at a temporal IoU of 0.5 | 0.49 (adaptive, default), 0.29 (threshold) | Measured, two methods |
| Blink timing (`detect_blinks`) | MPEBlink, test split, and simulated blinks | MAE of the onset and the offset against the annotated interval | 31 and 88 ms at 20 to 30 fps | Measured for the boundaries. The closing and opening phase and the velocities have no reference, and their limits by frame rate come from a simulation |
| Eye openness and PERCLOS (`eye_openness`, `perclos`) | | | | Not measured. A lowered gaze reads as a closed eye |
| Face cut by the border and head orientation checks (`FaceQuality`, `head_orientation`) | Example videos of the project | Head angles more than 10° off | 16 % without the checks, 2 % with them | Measured on one synthetic video, not a benchmark |
| Mouth openness and movement | FELT reference for RAVDESS | Pearson correlation | 0.93 and 0.83 | Measured |
| Face regions (`FaceRegions`) | CelebAMask-HQ | mIoU | 0.815 | Measured |
| Face tracking (`Face` with OC-SORT) | ECCV 2016 face tracking videos | MOTA | 53 % (recall 91 %, precision 72 %) | Measured |
| Facial expression (`FaceExpression`) | | | | Not measured |

Protocols and the complete results: [Face analysis](face-analysis.md).

### Physiological signals

| Module | Database | Metric | Result | Status |
| --- | --- | --- | --- | --- |
| Heart rate from the face, six rPPG methods (`Face2PPG`) | PURE | MAE of the heart rate | 0.6 bpm (POS, default) | Measured, 59 recordings |
| | UBFC-rPPG 1 and 2 | MAE | 0.4 and 1.0 bpm | Measured, 34 recordings |
| | LGI-PPGI | MAE | 4.8 bpm (1.3 at rest, 7.3 during exercise) | Measured, 24 recordings |
| | COHFACE | MAE | 12.0 bpm, above a constant guess (10.2 bpm) | Measured, 160 recordings. The methods fail in most of them |
| Pulse from a trained network (`ContrastPhys`) | | | | Not measured. The project distributes no weights for it yet |
| Online heart rate (`HeartRateEstimator`, the estimator of `Video(rppg=True)`) | | | | Not measured |
| Heart rate variability | | | | Not measured against a contact reference. The formulas are checked against closed-form definitions and against NeuroKit2 in the test suite |
| Respiration rate | | | | Not measured |

Protocols and the complete results, for every method on every database:
[rPPG heart rate](rppg-heart-rate.md).

### Body

| Module | Status |
| --- | --- |
| Person detection | Not measured |
| 2D pose | Not measured |
| 3D pose and canonicalization (3DPCNet) | Published. See the [roadmap](../roadmap.md) for the publication |
| Detection and head orientation with a virtual reality headset | Published. See the [roadmap](../roadmap.md) for the publication |
| Body-part segmentation | Not measured |
| Depth | Not measured |
| Tracking of people | Not measured |
| Camera motion | Not measured on a benchmark. The test suite checks it on synthetic motion |
| Joint angles and range of motion | Not measured |

The checkpoints of the detection, pose, segmentation and depth modules come from their
authors. The [Model Zoo](../model-zoo.md) lists them with their sources. Their
published scores are not repeated here, because they were not measured with this
library.

## Parts of a validation page

A new validation page follows this outline, so that the pages can be compared.

| Part | Content |
| --- | --- |
| Summary | The main results in a few lines, with the weakest result among them |
| Databases | Recordings, participants, sensors, conditions, the reference signal, and the subset that was used |
| Protocol | Every step from the raw data to the number, with the functions of the library and their settings |
| Metrics | The definition of each metric, how the recordings are combined, and how the value is read |
| Results | Every method on every database, then by condition, with a floor where possible |
| Choice of the default | The comparison that justifies the default, with a paired test |
| Limitations | What was not measured, and the conditions in which the module fails |
| Reproduction | Date, version of the library, environment, hardware, and what is not in the repository |

The pages are plain Markdown files in `docs/validation/` of the repository.
