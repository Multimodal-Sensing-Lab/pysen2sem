# Signals

The `pysen2sem.signals` subsystem turns pose, segmentation and video output into
**interpretable human-state signals**: a contactless heart rate from facial skin (rPPG),
keypoint motion features, anatomical joint angles and clinical range-of-motion (ROM), plus
the supporting DSP — filters, normalizers and signal-agreement metrics.

Everything is **plotter-free at the core**: the measurement functions return plain numbers,
NumPy arrays or DataFrames, and the live [`RPPGPlotter`][pysen2sem.signals.RPPGPlotter],
[`HeartRatePlotter`][pysen2sem.signals.HeartRatePlotter] and
[`JointAnglePlotter`][pysen2sem.signals.JointAnglePlotter] overlays are thin, optional
wrappers you can drop onto any video frame.

Import from the subsystem namespace:

```python
from pysen2sem.signals import (
    POS, HeartRateEstimator, FaceSkinExtractor, bvp_to_hr,   # rPPG
    CameraMotionEstimator, CameraMotionAnalyzer,             # camera / tracks
    joint_angles, compute_rom_angles, extract_keypoints_sequence,  # motion / ROM
    bandpass_filter, z_score_normalize, compute_plv,          # DSP / metrics
)
```

## What the subsystem provides

| Area | Key API | Output | Guide section |
| --- | --- | --- | --- |
| rPPG extraction | [`POS`][pysen2sem.signals.POS], `CHROM`, `LGI`, `OMIT`, `GREEN`, `LAB` | BVP from an RGB skin trace `(3, N)` | [rPPG / Heart Rate](#rppg-heart-rate) |
| Offline rPPG pipeline | [`Face2PPG`][pysen2sem.signals.Face2PPG], [`FaceNormalizer`][pysen2sem.signals.FaceNormalizer] | Pulse and heart rate of a whole recording from a geometrically normalized face | [Face2PPG](#offline-the-face2ppg-pipeline) |
| Skin ROI | [`FaceSkinExtractor`][pysen2sem.signals.FaceSkinExtractor] | SegFace skin mask + canvases | [rPPG / Heart Rate](#rppg-heart-rate) |
| HR / SNR | [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator], [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr], [`bvp_snr`][pysen2sem.signals.bvp_snr] | bpm, dB | [rPPG / Heart Rate](#rppg-heart-rate) |
| HR / rPPG overlays | [`RPPGPlotter`][pysen2sem.signals.RPPGPlotter], [`HeartRatePlotter`][pysen2sem.signals.HeartRatePlotter] | on-frame panels | [rPPG / Heart Rate](#rppg-heart-rate) |
| RR intervals | [`bvp_to_rri`][pysen2sem.signals.bvp_to_rri], [`correct_rr_artifacts`][pysen2sem.signals.correct_rr_artifacts] | inter-beat intervals (ms) | [Heart-Rate Variability](#heart-rate-variability-hrv) |
| HRV | [`compute_hrv`][pysen2sem.signals.compute_hrv], [`hrv_time`][pysen2sem.signals.hrv_time], `hrv_frequency`, `hrv_nonlinear` | RMSSD/SDNN/pNN50/SD1/SD2/LF-HF | [Heart-Rate Variability](#heart-rate-variability-hrv) |
| Respiration | [`respiration_from_pulse`][pysen2sem.signals.respiration_from_pulse], [`respiration_from_motion`][pysen2sem.signals.respiration_from_motion] | breaths/min | [Respiration](#respiration) |
| HRV / respiration overlays | [`HRVPlotter`][pysen2sem.signals.HRVPlotter], [`RespirationPlotter`][pysen2sem.signals.RespirationPlotter] | on-frame panels | [HRV](#heart-rate-variability-hrv) · [Respiration](#respiration) |
| Camera / compensated tracks | [`CameraMotionEstimator`][pysen2sem.signals.CameraMotionEstimator], [`CameraMotionAnalyzer`][pysen2sem.signals.CameraMotionAnalyzer] | background pixels/angles and per-track residuals | [Camera-motion guide](camera-motion.md) |
| Keypoint sequences | [`extract_keypoints_sequence`][pysen2sem.signals.extract_keypoints_sequence], centroids | pandas DataFrames | [Motion, Joint Angles & ROM](#motion-features-joint-angles-rom) |
| Motion features | [`compute_all_motion_features`][pysen2sem.signals.compute_all_motion_features] | velocity / accel / angles | [Motion, Joint Angles & ROM](#motion-features-joint-angles-rom) |
| Joint angles | [`joint_angles`][pysen2sem.signals.joint_angles], [`compute_all_joint_angles`][pysen2sem.signals.compute_all_joint_angles] | angles (see the [units note](#warning-degrees-vs-radians)) | [Motion, Joint Angles & ROM](#motion-features-joint-angles-rom) |
| Clinical ROM | [`compute_rom_angles`][pysen2sem.signals.compute_rom_angles], [`JointAnglePlotter`][pysen2sem.signals.JointAnglePlotter] | degrees + overlay | [Motion, Joint Angles & ROM](#motion-features-joint-angles-rom) |
| Face geometry | [`eye_aspect_ratio`][pysen2sem.signals.eye_aspect_ratio], [`mouth_aspect_ratio`][pysen2sem.signals.mouth_aspect_ratio], [`iris_position`][pysen2sem.signals.iris_position] | ratios per frame | [Face signals](#face-signals) |
| Face over time | [`detect_blinks`][pysen2sem.signals.detect_blinks], [`blink_rate`][pysen2sem.signals.blink_rate], [`eye_openness`][pysen2sem.signals.eye_openness], [`perclos`][pysen2sem.signals.perclos], [`head_orientation`][pysen2sem.signals.head_orientation], [`mouth_movement`][pysen2sem.signals.mouth_movement], [`face_feature_sequence`][pysen2sem.signals.face_feature_sequence], [`face_window_summary`][pysen2sem.signals.face_window_summary] | events, rates, DataFrames | [Face signals](#face-signals) |
| Filters | `bandpass_filter`, `highpass_filter`, `notch_filter`, … | filtered arrays | [Filters & Normalization](#filters-normalization) |
| Normalization | `z_score_normalize`, `min_max_normalize`, … | scaled series | [Filters & Normalization](#filters-normalization) |
| Signal metrics | `compute_plv`, `calculate_pearson_correlation`, `compute_rmse`, `calculate_dtw_distance` | agreement scores | [Signal metrics](#signal-metrics) |

---

## rPPG / Heart Rate

Remote photoplethysmography (rPPG) recovers the cardiac blood-volume pulse from tiny colour
changes in facial skin, giving a **contactless heart rate** from ordinary RGB video. The
pipeline is:

```
FaceSkinExtractor          RGB skin trace          POS / CHROM / LGI / OMIT …    band-pass        bvp_to_hr
(SegFace skin mask)  ──▶   mean (3, N)      ──▶    BVP candidate           ──▶  0.75–4 Hz  ──▶   Welch-PSD peak  ──▶  HR (bpm)
```

![Contactless rPPG heart-rate overlay: SegFace parsing + skin ROI drive the live pulse and heart rate.](../images/rppg_heartrate_overlay.png)

### Which entry point to use

The framework has two ways to get a heart rate from a face video. They share the six
methods, the band-pass filter and [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr]. They differ
in the face region and in the part of the signal that is processed at a time.

| | Online: `Video(rppg=True)` and [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] | Offline: [`Face2PPG`][pysen2sem.signals.Face2PPG] |
| --- | --- | --- |
| Purpose | Live or streaming video, overlay panels, HRV and respiration | Heart rate of one person over a whole recording |
| Face region | SegFace skin mask | Geometrically normalized face |
| Processing | Method and band-pass filter on a sliding window | Method, detrending and band-pass filter on the whole recording |
| Result | `vitals` of each frame, the JSON file and the overlay | [`Face2PPGResult`][pysen2sem.signals.Face2PPGResult]: pulse, heart rate of each window, color traces |
| Validation | Not measured | Measured on four public databases |

The numbers of the [rPPG validation](../validation/rppg-heart-rate.md) describe the offline
pipeline. They were not measured with `Video(rppg=True)`. The same page compares the face
regions with the offline processing, and the normalized face has the lower error when the
face moves ([Region of interest](../validation/rppg-heart-rate.md#region-of-interest)).
Use `Face2PPG` when the heart rate of a recording is a result that will be reported. Use
the online estimator for display and for the signals that `Face2PPG` does not give.

### Extraction methods

Each method is a small class constructed with the frame rate and applied to an RGB skin trace
of shape `(3, N)` (rows ordered R, G, B). `.apply(trace)` returns the 1-D BVP.

| Method | Class | Reference / idea |
| --- | --- | --- |
| POS | [`POS`][pysen2sem.signals.POS] | Plane-Orthogonal-to-Skin (Wang et al., 2017) — the default |
| CHROM | `CHROM` | Chrominance-based (de Haan & Jeanne) |
| LGI | `LGI` | Local Group Invariance |
| OMIT | `OMIT` | Orthogonal Matrix Image Transformation |
| GREEN | [`GREEN`][pysen2sem.signals.GREEN] | The green channel alone (Verkruysse et al., 2008), the reference baseline |
| LAB | [`LAB`][pysen2sem.signals.LAB] | The a* channel of the CIE L\*a\*b\* color space (Yang et al., 2016) |

The six methods are compared on four public databases, with one protocol, in the
[rPPG validation](../validation/rppg-heart-rate.md). The default of the framework is the method with
the lowest error in that comparison.

### Low-level: one method on a skin trace

When you already have an RGB skin trace, run a single method, band-pass it, and read the HR
off the Welch power-spectral-density peak:

```python
from pysen2sem.signals import POS, bandpass_filter, bvp_to_hr

# rgb_trace: np.ndarray of shape (3, N) — rows R, G, B; one column per frame
bvp = POS(fps=30).apply(rgb_trace)                 # blood-volume-pulse candidate
clean = bandpass_filter(bvp, 0.75, 4.0, fs=30)     # keep the 45–240 bpm band
hr_bpm, times = bvp_to_hr(clean, fps=30)           # per-window HR (bpm) + window-centre times
print(hr_bpm[-1])                                  # latest estimate
```

!!! info "bvp_to_hr returns a per-window series"
    [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr] returns `(hr_bpm, times)` — arrays of the
    per-window heart rate and the window-centre timestamps. For a single number take
    `hr_bpm[-1]`. Score a full HR series against a reference with
    [`hr_errors`][pysen2sem.signals.hr_errors] (MAE / RMSE / MAPE / Pearson) and quantify
    pulse quality with the de Haan SNR via [`bvp_snr`][pysen2sem.signals.bvp_snr].

### High-level: streaming HeartRateEstimator

[`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] wraps the whole flow in a
sliding window. Feed it frames plus a skin ROI (from
[`FaceSkinExtractor`][pysen2sem.signals.FaceSkinExtractor]) and read the smoothed HR / SNR
after each call. `FaceSkinExtractor` runs SegFace, which **detects faces itself** — no
separate face detector or hard-coded ROI.

```python
import cv2
from pysen2sem.signals import FaceSkinExtractor, HeartRateEstimator

fs = FaceSkinExtractor(device=0)                   # SegFace skin parsing
est = HeartRateEstimator("POS", fps=30,            # POS / CHROM / LGI / OMIT / GREEN / LAB
                         hr_band=(0.75, 4.0), window_sec=10.0)

cap = cv2.VideoCapture("face.mp4")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    mask, skin_canvas = fs.extract(frame)          # skin ROI mask + skin-only canvas
    if mask.any():
        est.update(frame, roi_mask=mask)           # rPPG on the segmented skin
    print(est.hr, est.snr)                         # HR (bpm), de Haan SNR (dB); None until the window fills
cap.release()
```

!!! tip "Three ways to feed the estimator"
    - `est.update(frame, roi_mask=mask)` — segmentation-based (preferred; `roi_mask` wins over `box`).
    - `est.update(frame, box=(x1, y1, x2, y2))` — a face box; the built-in forehead/cheek skin ROI is sampled (a lightweight fallback when you do not run segmentation).
    - `est.push_rgb(r, g, b)` — feed one mean-RGB sample per frame when you do your own ROI.

??? note "One SegFace pass for both the ROI and a display canvas"
    [`FaceSkinExtractor.analyze`][pysen2sem.signals.FaceSkinExtractor] runs the segmenter
    once and returns a [`FaceParsing`][pysen2sem.signals.FaceParsing] named tuple with
    everything derived from that single inference:

    ```python
    fp = fs.analyze(frame)   # one SegFace pass
    fp.skin_mask       # bool (H, W)  — the skin ROI for rPPG
    fp.skin_canvas     # BGR (H, W, 3) — skin pixels only (display)
    fp.parsing_canvas  # BGR (H, W, 3) — all 19 CelebAMask-HQ classes colorized
    fp.seg_map         # int (H, W)   — raw class-index map
    est.update(frame, roi_mask=fp.skin_mask)
    ```

    Re-segmenting every few frames (the face region moves slowly) and reusing the mask in
    between keeps the loop fast — see `examples/rppg_vitals.py`.

### Live overlays

The heart rate is derived from the same BVP signal that the pulse trace shows, so **share one
estimator** across both plotters and the rPPG is computed once per frame.
[`RPPGPlotter`][pysen2sem.signals.RPPGPlotter] draws the band-passed pulse trace;
[`HeartRatePlotter`][pysen2sem.signals.HeartRatePlotter] draws the waveform + bpm + SNR.

=== "Shared estimator (compute once)"

    ```python
    import cv2
    from pysen2sem.signals import (
        FaceSkinExtractor, HeartRateEstimator, RPPGPlotter, HeartRatePlotter,
    )

    fs = FaceSkinExtractor(device=0)
    est = HeartRateEstimator("POS", fps=30.0)
    sig = RPPGPlotter(estimator=est)          # rPPG / BVP pulse
    hrp = HeartRatePlotter(estimator=est)     # derived HR (bpm)

    cap = cv2.VideoCapture("face.mp4")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        mask, _ = fs.extract(frame)
        if mask.any():
            est.update(frame, roi_mask=mask)  # compute rPPG once
        frame = sig.attach_to_frame(frame, position="top_right")
        frame = hrp.attach_to_frame(frame, position="top_right",
                                    above_element_height=sig.canvas_height)
        cv2.imshow("rPPG", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    ```

=== "Standalone plotter (builds its own estimator)"

    ```python
    from pysen2sem.signals import HeartRatePlotter

    hrp = HeartRatePlotter(method="POS", fps=30.0)   # owns a HeartRateEstimator
    for frame, skin_mask in stream:
        hrp.update(frame, roi_mask=skin_mask)        # delegates to the estimator
        frame = hrp.attach_to_frame(frame, position="bottom_right")
    ```

!!! note "All bands are configurable"
    The analysis band is `hr_band=(0.75, 4.0)` Hz (45–240 bpm) by default and drives both the
    band-pass and the HR search. `window_sec` sets the sliding-window length; `smooth_hr`
    reports the median HR over recent windows. A full standalone example (overlaying face
    parsing, skin ROI, the rPPG pulse, HR, HRV and respiration) lives in
    `examples/rppg_vitals.py`.

### Offline: the Face2PPG pipeline

[`Face2PPG`][pysen2sem.signals.Face2PPG] measures the pulse of one person over a whole
recording. It follows the pipeline of the Face2PPG paper (Álvarez Casado and Bordallo
López, IEEE JBHI, 2023) with a geometrically normalized face. The dynamic selection of
face regions of the paper is not part of the framework yet.

1. The face is detected on the first frame and then followed with its own face mesh. The
   detector runs again only when the mesh is lost, because a detection at regular
   intervals moves the measured region periodically and can appear as a line in the
   spectrum.
2. Each frame is warped to a face of fixed shape and size
   ([`FaceNormalizer`][pysen2sem.signals.FaceNormalizer]). The warp uses a mesh of 126
   triangles over 85 points: 68 landmarks, 6 cheek points and 11 forehead points. The
   eyes and the inside of the mouth stay outside the mesh. After the warp each pixel
   shows the same place of the face in every frame, also when the head turns or the
   person talks.
3. The mean color of the normalized face gives one R, G, B sample per frame.
4. The chosen method converts the color trace to a pulse signal. The slow trend is
   removed with the smoothness priors detrending of Tarvainen et al. (2002), with a
   cutoff of 0.3 Hz, and the signal is limited to 0.75 to 4 Hz with a zero-phase filter.
5. The heart rate is the peak of the Welch spectrum in windows of 10 s, every second.

![A frame with the 85 points and the triangle mesh, the normalized face, and the normalized face with the fixed mesh.](../images/face2ppg_normalization.jpg)

*Left: a frame with the 85 points and the triangle mesh. Middle: the normalized face,
which is the region that is measured. Right: the normalized face with the fixed mesh. The
person in the image is computer generated.*

```python
from pysen2sem.signals import Face2PPG, rgb_to_bvp, bvp_to_hr

pipeline = Face2PPG("POS", device="cuda")    # POS, CHROM, LGI, OMIT, GREEN or LAB
result = pipeline.run("face.mp4")

result.mean_hr             # mean heart rate (bpm)
result.hr, result.times    # heart rate per window (bpm) and window centers (s)
result.bvp                 # pulse signal, one sample per frame
result.rgb                 # (3, N) color trace of the normalized face, rows R, G, B
result.valid               # frames in which the face was measured

# A second method on the same trace, without reading the video again
chrom = rgb_to_bvp(result.rgb, result.fps, "CHROM")
hr_chrom, _ = bvp_to_hr(chrom, result.fps)
```

`run` also accepts any iterable of BGR frames together with `fps`. When the camera gives
a time for every frame, push the frames one by one and pass the times, so that the color
samples are put on an even time grid before the analysis. Dropped frames otherwise move
the peak of the spectrum:

```python
pipeline.reset()
for frame in frames:
    pipeline.push(frame)
result = pipeline.result(fps=30.0, times=frame_times)   # frame_times in seconds
```

[`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp] is the signal part alone, for a trace that
was extracted elsewhere. The result also holds the color trace of each half of the face
(`result.sides`) and, with `Face2PPG(grid=9)`, of a grid of cells (`result.grid`). These
are the inputs of a selection of regions, which the framework does not do yet.

The heart rate of a window is the highest peak of its spectrum. `Face2PPG(selection="lobes")`
and `bvp_to_hr(..., selection="lobes")` choose it among the three strongest lobes with the
estimates of the earlier windows, as the original evaluation code of Face2PPG did. The
series is then smoother, and an estimate depends on the estimates before it. The
[rPPG validation](../validation/rppg-heart-rate.md#selection-among-spectral-lobes)
compares the two: the plain peak has the lower error on the databases on which the
methods work, and it is the default.

The method and the filters run once on the whole recording. With
`Face2PPG(scope="window")`, or [`rgb_to_hr`][pysen2sem.signals.rgb_to_hr] with
`scope="window"` for a trace that was extracted elsewhere, each window of 10 s is
converted and filtered on its own:

```python
from pysen2sem.signals import rgb_to_hr

hr, times = rgb_to_hr(rgb_trace, fps=30.0, method="OMIT", scope="window")
```

The two scopes have the same error in the
[rPPG validation](../validation/rppg-heart-rate.md#processing-in-windows). The whole
recording is the default, because it needs one conversion instead of one for each
window.

The detrending is a high-pass filter with a cutoff of 0.3 Hz (`detrend_cutoff`), for
every length of signal and every frame rate. `detrend_cutoff=None` selects the rule of
[`detrend_advanced`][pysen2sem.signals.detrend_advanced], whose cutoff follows the
length of the signal. With that rule a window of 10 s is filtered inside the heart rate
band, and heart rates under 60 bpm can be read at twice their value, see
[Detrending](../validation/rppg-heart-rate.md#detrending).

#### A trained network on the same face

The six methods combine the mean color of the face with fixed rules.
[`ContrastPhys`][pysen2sem.signals.ContrastPhys] runs a trained network on the pixels of
the face instead: the 3D convolutional network of Contrast-Phys (Sun and Li, 2022). Its
input is a crop of the face oval on a black background
([`face_oval_crop`][pysen2sem.signals.face_oval_crop]), which `Face2PPG(crops=72)` stores
for each frame:

```python
from pysen2sem.signals import ContrastPhys, Face2PPG, bvp_to_hr

result = Face2PPG(crops=72, device="cuda").run("subject.mp4")
model = ContrastPhys("contrastphys.pt", device="cuda")    # a weight file that you provide
bvp = model.predict(result.crops, result.fps)             # needs at least 300 frames
hr, times = bvp_to_hr(bvp, result.fps)
```

The project does not distribute weights for this network yet, and the network is not
part of the [rPPG validation](../validation/rppg-heart-rate.md). The accuracy of a
trained network depends on its training data, so validate a weight file on your own
recordings before you rely on it. The six methods need no training, and POS stays the
default.

!!! note "Differences from the original Face2PPG code"
    The landmarks come from the face mesh of the framework, reduced to the 68 points of
    the original scheme. The original code used a detector of 68 landmarks. The mesh,
    the fixed shape and the measured region are those of the original code. The
    band-pass filter is zero-phase. All methods receive the unfiltered color trace and
    the pulse is filtered afterwards. The original code filtered the color channels
    before OMIT, and `rgb_to_bvp(..., "OMIT", filtering="pre")` reproduces that order.

---

## Heart-Rate Variability (HRV)

HRV is the beat-to-beat variation of the heart rhythm, computed from the **RR-interval**
(inter-beat) series — not from the raw pulse. From the same rPPG BVP window, the pipeline is:

```
BVP  ──▶  detect_pulse_peaks  ──▶  bvp_to_rri  ──▶  correct_rr_artifacts  ──▶  compute_hrv
(pulse)   systolic peaks          RR intervals (ms)   Lipponen–Tarvainen        HRV indices
```

- [`bvp_to_rri`][pysen2sem.signals.bvp_to_rri] turns the pulse into an RR-interval series;
  [`detect_pulse_peaks`][pysen2sem.signals.detect_pulse_peaks] exposes the peak detector.
- [`find_rr_artifacts`][pysen2sem.signals.find_rr_artifacts] /
  [`correct_rr_artifacts`][pysen2sem.signals.correct_rr_artifacts] clean ectopic/missed beats
  (Lipponen & Tarvainen, 2019) before analysis.
- [`compute_hrv`][pysen2sem.signals.compute_hrv] returns the indices across three domains —
  [`hrv_time`][pysen2sem.signals.hrv_time] (RMSSD, SDNN, pNN50, …),
  [`hrv_frequency`][pysen2sem.signals.hrv_frequency] (VLF/LF/HF power, LF/HF) and
  [`hrv_nonlinear`][pysen2sem.signals.hrv_nonlinear] (Poincaré SD1/SD2,
  [`sample_entropy`][pysen2sem.signals.sample_entropy] /
  [`approximate_entropy`][pysen2sem.signals.approximate_entropy]).
- Validate a computed series against a reference with
  [`hrv_errors`][pysen2sem.signals.hrv_errors].

The [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] reads HRV off the **same
sliding window** it uses for HR — no extra buffering:

```python
from pysen2sem.signals import FaceSkinExtractor, HeartRateEstimator

fs  = FaceSkinExtractor(device=0)
est = HeartRateEstimator("POS", fps=30, window_sec=60)   # HRV needs a LONG window

for frame in frames:
    mask, _ = fs.extract(frame)
    if mask.any():
        est.update(frame, roi_mask=mask)

rri_ms, t = est.rri(correct=True)     # artefact-corrected RR intervals (ms)
hrv = est.hrv()                       # {'RMSSD':…, 'SDNN':…, 'SD1':…, 'LFHF':…, …}
```

!!! warning "HRV needs a long, still window"
    Frequency-domain (LF/HF) and stable time-domain indices need **~60 s** of clean pulse.
    On short clips or with head motion the RR series is noisy and HRV values inflate wildly
    (RMSSD/SDNN in the hundreds of ms) — use `window_sec=60`, a steady front-facing subject,
    and good lighting. The math is numerically cross-checked against NeuroKit2.

**Live overlay** — [`HRVPlotter`][pysen2sem.signals.HRVPlotter] shares the estimator with the
HR/rPPG panels (one rPPG computation per frame) and renders the HRV grid:

```python
from pysen2sem.signals import HRVPlotter
hrv_panel = HRVPlotter(estimator=est)          # share the same estimator
frame = hrv_panel.attach_to_frame(frame, position="top_right")
```

In the [`Video`][pysen2sem.Video] pipeline, just pass `hrv=True` (see the
[Video guide](video.md#vitals-rppg-heart-rate-hrv-respiration)).

---

## Respiration

Respiration rate (breaths/min) is recovered **contactlessly two ways** — pick per what your
footage shows:

| Source | Function | From | Needs |
| --- | --- | --- | --- |
| Pulse amplitude (RIAV) | [`respiration_from_pulse`][pysen2sem.signals.respiration_from_pulse] | rPPG BVP modulation | face/skin ROI |
| RR variation (RSA) | [`respiration_from_rri`][pysen2sem.signals.respiration_from_rri] | RR-interval series | face/skin ROI |
| Shoulder / torso motion | [`respiration_from_motion`][pysen2sem.signals.respiration_from_motion] | pose keypoints (shoulders 5/6) | pose (no face) |

All three read the dominant in-band frequency via
[`respiration_rate_from_signal`][pysen2sem.signals.respiration_rate_from_signal].

```python
# Pulse-derived (shares the rPPG estimator): RIAV amplitude or RSA
rr_pulse = est.respiration_rate("pulse")     # breaths/min
rr_rsa   = est.respiration_rate("rsa")

# Motion-derived: reuse the per-frame pose records (no face, no extra inference)
from pysen2sem.signals import respiration_from_motion
records = s2s.Video(source="in.mp4", pose=s2s.Pose.Person()).run()   # VideoResults of frames
resp_wave, rr_motion = respiration_from_motion(records, original_fps=30.0)
```

!!! tip "Which source?"
    Face clearly visible → **pulse** (comes free with the rPPG estimator). Face occluded /
    far / masked (e.g. a **VR headset**) but the torso is visible → **motion**, which tracks
    the breathing rise-and-fall of the shoulders.

**Live overlay** — [`RespirationPlotter`][pysen2sem.signals.RespirationPlotter] (labelled
`PULSE` or `MOTION`). In the [`Video`][pysen2sem.Video] pipeline set `respiration=True` and
choose `respiration_source="pulse"` or `"motion"` — see the
[Video guide](video.md#vitals-rppg-heart-rate-hrv-respiration).

---

## Motion features, Joint Angles & ROM

From per-frame pose instances (the `instances` list in
[`Video`][pysen2sem.Video] / `Result.to_dict()` output), the motion tools build keypoint
trajectories, derive velocity/acceleration, and measure anatomical joint angles and clinical
ROM.

### Keypoint sequences & centroids

[`extract_keypoints_sequence`][pysen2sem.signals.extract_keypoints_sequence] produces a
**wide** DataFrame (one row per frame/person, columns `{k}_x`, `{k}_y`, `{k}_confidence` for
2D and `3d_{k}_x/_y/_z` for 3D). Before extracting, you can synthesize reference keypoints:

| Helper | Adds keypoint id | Definition |
| --- | --- | --- |
| [`add_head_centroid`][pysen2sem.signals.add_head_centroid] | `133` | mean of face keypoints |
| [`add_body_centroid`][pysen2sem.signals.add_body_centroid] | `134` | mean of the 17 COCO body joints |
| [`add_pelvic_centroid`][pysen2sem.signals.add_pelvic_centroid] | `135` | midpoint of the hips (ids 11 & 12) — default motion reference |

```python
from pysen2sem.signals import (
    add_pelvic_centroid, extract_keypoints_sequence,
    get_relative_coordinates, compute_all_motion_features,
    resample_dataframe_by_interpolation,
)

# `data` = frame/instance records from Video.run(...) or Result.to_dict()["instances"]
# `pose` is your Pose estimator
data = add_pelvic_centroid(data, pose.architecture)          # id 135 = hip midpoint
kp_df = extract_keypoints_sequence(data, candidate_key_points=list(range(17)) + [135])
rel = get_relative_coordinates(kp_df, reference_point_id=135)  # pelvis-centered (translation-invariant)
motion_df = compute_all_motion_features(rel)                   # + velocity, acceleration, joint angles
motion_df = resample_dataframe_by_interpolation(motion_df, input_fs=video_fps, output_fs=30)
```

!!! note "Single-keypoint extraction"
    For one keypoint's trajectory use
    [`extract_keypoint_sequence_2d`][pysen2sem.signals.extract_keypoint_sequence_2d] /
    [`extract_keypoint_sequence_3d`][pysen2sem.signals.extract_keypoint_sequence_3d]
    (tidy long-form). Slice one keypoint's feature columns out of a motion DataFrame with
    [`get_keypoint_features`][pysen2sem.signals.get_keypoint_features] and pick the columns
    for a feature type (`coordinates` / `velocity` / `acceleration` / `angles`) with
    [`select_feature_data`][pysen2sem.signals.select_feature_data]. See `examples/motion.py`.

### Joint angles (per frame)

[`joint_angles`][pysen2sem.signals.joint_angles] measures the interior angle at each of the
eight major joints (left/right shoulder, elbow, hip, knee) directly on one frame's keypoints —
no plotter needed. [`compute_rom_angles`][pysen2sem.signals.compute_rom_angles] measures
clinical range-of-motion movements (hip flexion / extension / abduction / adduction) against a
body reference axis.

```python
import pysen2sem as s2s
from pysen2sem.signals import joint_angles, compute_rom_angles

result = s2s.Pose.Person().predict(frame)
kps = result[0]            # an Instance; a Keypoints collection or a dict list also works

joint_angles(kps)                                       # {'leftElbow': 152.3, 'leftKnee': 174.1, ...}  degrees
joint_angles(kps, joints=["leftElbow", "rightElbow"])   # subset
compute_rom_angles(kps, movements=["leftHipFlexion"])   # {'leftHipFlexion': 12.4}  degrees
```

Both return `dict[str, float]` for only the confidently measured joints (all three involved
keypoints must clear `conf_threshold`, default `0.3`).

#### <a id="warning-degrees-vs-radians"></a>

!!! warning "Units: degrees vs radians"
    The per-frame functions and the whole-sequence function report angles in **different
    units** — a real quirk of the API, so be explicit about which you consume:

    | Function | Scope | Unit |
    | --- | --- | --- |
    | [`joint_angles`][pysen2sem.signals.joint_angles] | one frame | **degrees** |
    | [`compute_rom_angles`][pysen2sem.signals.compute_rom_angles] | one frame | **degrees** |
    | [`compute_all_joint_angles`][pysen2sem.signals.compute_all_joint_angles] | whole DataFrame (`ang_2d_*` / `ang_3d_*` columns) | **radians** |

    So `compute_all_joint_angles` (and the `ang_*` columns produced inside
    [`compute_all_motion_features`][pysen2sem.signals.compute_all_motion_features]) are in
    radians — apply `numpy.degrees(...)` if you want to compare them with the per-frame
    `joint_angles` output.

### Live joint-angle & ROM overlay

[`JointAnglePlotter`][pysen2sem.signals.JointAnglePlotter] renders the interior angles and
(optionally) ROM as compact 2-column (left | right) grid panels — each cell shows a label,
the live value in degrees, a 0–180° gauge and a sparkline. The definitions are shared with
`pysen2sem.signals.motion.features`, so the panel and any skeleton arcs agree.

=== "End-to-end via Video"

    ```python
    import pysen2sem as s2s

    s2s.Video(
        source="in.mp4",
        detector=s2s.Detection.Person(),
        pose=s2s.Pose.Person(),          # whole-body pose feeds the angle panel
        plot_angles=True,               # interior joint-angle grid (left side)
        rom=True,                       # add clinical ROM grid + skeleton canvas
        # angle_joints=["leftElbow", "rightElbow", "leftKnee", "rightKnee"],  # optional subset
        # rom_render=False,             # keep ROM values in the grid but hide the skeleton canvas
    ).run(output_video="out_angles.mp4", output_json="poses.json")
    ```

=== "Standalone, frame by frame"

    ```python
    import cv2
    import pysen2sem as s2s
    from pysen2sem.signals import JointAnglePlotter

    pose = s2s.Pose.Person()
    plotter = JointAnglePlotter(rom=True, fps=30.0)   # 8 joints + clinical ROM

    cap = cv2.VideoCapture("in.mp4")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose_results = pose.predict(frame).to_dict()["instances"]
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        plotter.update(pose_results, frame_time=t)
        frame = plotter.attach_to_frame(frame, position="top_left")  # joint + ROM grids
        cv2.imshow("joint angles", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    ```

See `examples/joint_angle_overlay.py` for both paths.

---

## Face signals

Facial geometry measured from face landmarks, and the per-face signals built on it.
The landmarks come from [`FaceLandmarks`][pysen2sem.FaceLandmarks] (the 478-point
`"FACEMESH"`) or from a COCO-WholeBody pose model, whose ids 23–90 are a 68-point face.
The two layouts number their points differently, so the layout is read from the
keypoints; plain dicts must name it (`layout="FACEMESH"` or `"WHOLEBODY"`).

### Per frame

| Function | Measures |
| --- | --- |
| [`eye_aspect_ratio`][pysen2sem.signals.eye_aspect_ratio] | lid opening over eye width per eye (Soukupová & Čech 2016); ≈ 0.25–0.35 open, → 0 closed |
| [`mouth_aspect_ratio`][pysen2sem.signals.mouth_aspect_ratio] | inner-lip gap at the midline over mouth-corner width, built like the EAR; 0 with the lips closed |
| [`iris_position`][pysen2sem.signals.iris_position] | iris centre within each eye, in eye widths (FACEMESH only) |

```python
import pysen2sem as s2s

faces = s2s.FaceLandmarks()(frame, s2s.Face()(frame))
s2s.signals.eye_aspect_ratio(faces[0])      # {'left': 0.29, 'right': 0.31, 'mean': 0.30}
s2s.signals.mouth_aspect_ratio(faces[0])    # 0.08
s2s.signals.iris_position(faces[0])         # {'x': 0.52, 'y': -0.03, ...}

# The same eye measure from a WholeBody pose, no face model needed:
person = s2s.Pose.Custom(model=s2s.Models.Pose.ViTPose.WholeBody.b_wholebody)(frame)[0]
s2s.signals.eye_aspect_ratio(person)
```

### Over a video

These read the faces of a [`Video`][pysen2sem.Video] run — `FrameResult.faces` — and
follow a face by its `id`, the track id of the subject it belongs to (see
[Faces in a video](face.md#faces-in-a-video)). Every processed frame counts: a frame in
which the face is absent, or has no face mesh, is a gap that interrupts a blink, a
movement estimate and a summary window. Frames skipped by `Video(fps=...)` are not
gaps. Times are the frame timestamps; a record without one is rejected.

| Function | Output |
| --- | --- |
| [`face_feature_sequence`][pysen2sem.signals.face_feature_sequence] | DataFrame, one row per face per frame: box, head pose, EAR, MAR, iris, expression, gaze, quality, skin fraction |
| [`detect_blinks`][pysen2sem.signals.detect_blinks] | DataFrame of blinks: `start`, `end`, `duration`, `min_ear`, `depth`, the timing (`onset`, `apex`, `offset`, `closing_time`, `opening_time`, `closing_velocity`, `opening_velocity`), `amplitude`, `partial` |
| [`blink_rate`][pysen2sem.signals.blink_rate] | blinks per minute over the time the face was present |
| [`eye_openness`][pysen2sem.signals.eye_openness] | DataFrame: `time`, `ear`, `openness` from the closed eye (0) to the open eye (1) of the same face, and the two levels of the scale |
| [`perclos`][pysen2sem.signals.perclos] | share of the measured time with the eye at least 80 % closed |
| [`head_orientation`][pysen2sem.signals.head_orientation] | DataFrame: `time`, `yaw`, `pitch`, `roll`, `turn`, `rejected`, without the samples that cannot be true |
| [`mouth_movement`][pysen2sem.signals.mouth_movement] | DataFrame: `time`, `mar`, `mar_movement`, `mar_velocity` |
| [`face_window_summary`][pysen2sem.signals.face_window_summary] | DataFrame, per face per frame: mean / std / min / max of each measure over the last `window` seconds, blinks in the window, dominant expression |

```python
results = s2s.Video("clip.mp4", detector=s2s.Face(), tracker=s2s.Tracker(),
                   face_stages=[s2s.FaceLandmarks(), s2s.FaceExpression()]).run()

blinks = s2s.signals.detect_blinks(results, detection_id=1)
rate = s2s.signals.blink_rate(results, detection_id=1)
motion = s2s.signals.mouth_movement(results, detection_id=1)
windows = s2s.signals.face_window_summary(results, window=5.0)

# Eye openness, PERCLOS and a cleaned head pose. Add FaceOrientation and FaceQuality to
# the face stages for the pose and for the check of faces cut by the image border.
eye = s2s.signals.eye_openness(results, detection_id=1)
closed_share = s2s.signals.perclos(results, detection_id=1)
pose = s2s.signals.head_orientation(results, detection_id=1)

# The fixed EAR threshold of the thesis validation, to reproduce or compare:
reference = s2s.signals.detect_blinks(results, detection_id=1, method="threshold")
```

- **Blinks.** `detect_blinks`, `blink_rate` and `face_window_summary` share two blink
  methods that read the mean EAR of the face. Both were scored on MPEBlink with the same
  protocol, and the default is the one with the better result (test split: F1 0.49
  against 0.29, see
  [Face validation](../validation/face-analysis.md#blink-detection-two-methods-on-the-same-protocol)).
    - `method="adaptive"` (default). A blink is a short dip of the EAR below the
      open-eye level of the same face, which is the running 70 % quantile of the EAR
      over one second. A dip is a blink when it is at least `min_depth` (0.35) of that
      level deep, lasts between 0.1 and 0.4 s, and the EAR returns on both sides. Eyes
      that close and stay closed, and closures longer than 0.4 s, are not counted. No
      threshold has to be tuned per person, head pose or camera.
    - `method="threshold"`. A blink is at least `min_closed_frames` (3) consecutive
      frames with the EAR below `threshold` (0.22), counted when the eye reopens. This
      is the rule of the thesis validation. The EAR depends on the face and the viewing
      angle, so `threshold` has to be tuned per camera setup. Use it to reproduce or
      compare with those results.
    - Each method takes only its own settings. `threshold=...` without
      `method="threshold"` is an error and not a silent switch of method.
    - A blink has `start` (first frame of the blink), `end` (first frame after it),
      `duration`, `min_ear` and `depth`, the depth of the dip as a fraction of the
      open-eye level (`NaN` with the threshold rule, which does not measure it).
- **Blink timing.** The adaptive method also times each blink between frames. `onset`
  and `offset` are the points at which the closure is at 30 % of the dip, on the way
  down and on the way back, `apex` is the lowest point, `closing_time` runs from the onset to the apex and
  `opening_time` from the apex to the offset. `closing_velocity` and `opening_velocity`
  are the peak rates of change of the closure in each phase, in open-eye levels per
  second. The timing is read from the closure with a short smoothing (0.07 s, none
  under about 50 frames per second), because the smoothing that the detection needs
  lengthens the closing phase.
    - The frame rate limits these columns. At 24 to 30 frames per second a closing
      phase is one or two frames long. On simulated blinks the closing time is then
      read 10 to 20 ms too long and the closing velocity about 20 % too low. Use 60
      frames per second or more when the two phases or the velocities matter. The
      numbers are in the
      [face validation guide](../validation/face-analysis.md#limits-of-the-timing-by-frame-rate).
    - `closing_time` plus `opening_time` is shorter than `duration`. The first is
      measured at 30 % of the dip, the second counts the frames of the event and is the
      one that was compared with the annotated blinks.
    - `amplitude` says how far the eye closed on the openness scale below, 1 when it
      closed as far as the deepest blinks of the face. `partial` is `True` when the
      amplitude is under 0.75. Both need at least three blinks of the face.
- **Eye openness.** The EAR of a closed eye is not zero, and the open and the closed
  value differ between faces. `eye_openness` puts the mean EAR of a face between two
  levels of the same face over the record: the open level (90 % quantile of the EAR)
  and the closed level (10 % quantile of the lowest EAR of its own blinks). With fewer
  than three detected blinks the closed eye of the face was not seen, and the openness
  is `NaN`. Both levels can be passed when they are known, for example from a
  calibration recording.
- **PERCLOS.** The share of the measured frames with an openness below 0.2, the P80
  form of the measure (Wierwille et al., 1994, and Dinges and Grace, 1998). The measure
  was defined for slow closures. `include_blinks=False` leaves the frames of the
  detected blinks out of the closed time. It is a descriptive statistic and not a
  verdict on drowsiness.

    !!! warning "PERCLOS needs a face that looks at the camera"
        The EAR falls when a person looks down, so a lowered gaze reads as a partly
        closed eye. On the film material of MPEBlink, 12 % of the frames outside the
        annotated blinks read as closed (1 % for the median face with eyes of 40
        pixels or more). Neither the openness nor PERCLOS was compared with a
        reference measurement of the eyelid. See the
        [face validation guide](../validation/face-analysis.md#eye-openness-and-perclos).

- **Head orientation over time.** `head_orientation` returns the angles of one face
  without three kinds of sample: a head that the model reads as turned away from the
  camera (the reading of [`FaceOrientation`][pysen2sem.FaceOrientation] for very small
  faces, which shows as a pitch and a roll near 180 degrees), a face cut by the image
  border, and an angle that jumps more than 35 degrees away from the median of its
  neighbours within 0.3 s. `turn` is the angle between the face direction and the
  camera axis, 0 for a face that looks into the camera and 90 for a profile.
- **Faces cut by the image border.** [`FaceQuality`][pysen2sem.FaceQuality] reports
  `truncation`, the share of the square face window that lies outside the frame.
  `eye_openness`, `perclos` and `head_orientation` treat a face above
  `max_truncation` (0.15) as not measured. The check needs `FaceQuality` among the face
  stages, and `max_truncation=None` switches it off. `detect_blinks` and `blink_rate`
  do not apply it, so that they stay as they were validated.
- **Blink rate.** Blinks divided by the time the face was in view — its frames times
  the mean processing interval — so frames without the face do not dilute it.
- **Mouth movement.** The absolute change of the MAR since the previous frame, and that
  change divided by the time between the frames; `0` on the first frame after a gap.
- **Window summary.** For each face, its most recent `round(window / interval)`
  frames in view, restarting when it leaves the view. Frames without a measure are
  skipped for that measure only.

!!! note "Validation"
    The geometry is checked against closed-form values on synthetic landmarks and, on
    two real face meshes committed as a test fixture, against the project's validation
    implementation. Blink counting, blink rate, mouth movement and the window summary
    reproduce that implementation on a scenario with gaps and edge cases, and blink
    detection is also cross-checked against an independent `scipy.signal.find_peaks`
    implementation (`tests/test_motion.py`). Blink counting there is the threshold
    rule. The adaptive blink method is tested on synthetic blinks of wide and narrow
    eyes, at 15 to 120 frames per second, with gaps, long closures and changes of
    level. The accuracy of both methods on real video is in the
    [face validation guide](../validation/face-analysis.md#blink-detection-two-methods-on-the-same-protocol).
    The blink timing is tested on simulated blinks with a known closing and opening
    phase at 30 to 240 frames per second. The eye openness, PERCLOS and the three checks
    of the head orientation are tested on synthetic series. What was measured on video,
    and what was not, is in the
    [face validation guide](../validation/face-analysis.md#blink-timing-eye-openness-and-reliability-checks).

---

## Filters & Normalization

DSP helpers for pre- and post-processing extracted signals. The band-pass used throughout the
rPPG pipeline is [`bandpass_filter`][pysen2sem.signals.bandpass_filter]: a Butterworth IIR
design taking the two cutoffs in Hz, applied **zero-phase** (`sosfiltfilt`) so that pulse-peak
timing — and therefore every R-R interval and HRV index derived from it — is preserved. It
raises rather than returning a phase-distorted result if the segment is too short to filter
zero-phase.

Also available: [`highpass_filter`][pysen2sem.signals.highpass_filter] /
[`lowpass_filter`][pysen2sem.signals.lowpass_filter] for one-sided bands, and
[`notch_filter`][pysen2sem.signals.notch_filter] to remove mains hum.

```python
from pysen2sem.signals import bandpass_filter, z_score_normalize

clean = bandpass_filter(bvp, 0.75, 4.0, fs=30)      # keep the 45–240 bpm heart-rate band
z = z_score_normalize(motion_df["9_x"])             # standardize a motion series (mean 0, std 1)
```

The normalizers ([`min_max_normalize`][pysen2sem.signals.min_max_normalize],
[`z_score_normalize`][pysen2sem.signals.z_score_normalize],
[`robust_scale_normalize`][pysen2sem.signals.robust_scale_normalize],
`max_abs_normalize`, and more) operate on a pandas `Series` and each handle constant / zero-
variance input gracefully. See the [Filters](../api/signals/filters.md) and
[Normalization](../api/signals/normalize.md) API pages for the full list and parameters.

---

## Signal metrics

Compare two 1-D signals (e.g. a video-estimated wrist trajectory against a reference). All
metrics first trim the inputs to a common length via
[`align_signals`][pysen2sem.signals.align_signals].

| Metric | Function | Range / meaning |
| --- | --- | --- |
| Phase Locking Value | [`compute_plv`][pysen2sem.signals.compute_plv] | `[0, 1]`, 1 = phase-locked |
| Phase synchrony | [`phase_synchrony`][pysen2sem.signals.phase_synchrony] | `[0, 1]`, mean abs. phase agreement |
| Pearson correlation | [`calculate_pearson_correlation`][pysen2sem.signals.calculate_pearson_correlation] | `[-1, 1]` (NaN for constant input) |
| Normalized cross-corr. | [`normalized_cross_correlation`][pysen2sem.signals.normalized_cross_correlation] | `[-1, 1]` at zero lag |
| RMSE | [`compute_rmse`][pysen2sem.signals.compute_rmse] | `>= 0`, same units as inputs |
| DTW distance | [`calculate_dtw_distance`][pysen2sem.signals.calculate_dtw_distance] | `>= 0`, robust to time shifts |
| Event synchronization | [`event_synchronization`][pysen2sem.signals.event_synchronization] | `[0, 1]`, matched-peak fraction |

```python
from pysen2sem.signals import (
    calculate_pearson_correlation, calculate_dtw_distance,
    compute_rmse, compute_plv,
)

r   = calculate_pearson_correlation(reference, estimate)
dtw = calculate_dtw_distance(reference, estimate)
rmse = compute_rmse(reference, estimate)
plv = compute_plv(reference, estimate)
```

See `examples/motion.py` for a full 2D-vs-3D comparison and the
[Signal Metrics](../api/signals/evaluate.md) API page for details.

---

## See also

- [Signals API reference](../api/signals/index.md) — the full auto-generated docs, including:
    - [rPPG / heart rate](../api/signals/rppg.md)
    - [Motion features & angles](../api/signals/motion.md)
    - [Face signals](../api/signals/face.md)
    - [Filters](../api/signals/filters.md)
    - [Normalization](../api/signals/normalize.md)
    - [Signal metrics](../api/signals/evaluate.md)
    - [Plotting overlays](../api/signals/plotting.md)
- Related guides: [Pose](pose.md) · [Segmentation](segmentation.md) · [3D Pose](pose3d.md) · [Video pipeline](video.md)
- [Result objects](../api/results.md) — the `instances` / `keypoints` structures the motion tools consume.
