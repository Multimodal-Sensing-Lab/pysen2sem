"""Face signals over a video: per-face table, blinks, mouth movement, window summaries.

These read the faces of a [`Video`][pysen2sem.Video] run
([`FrameResult.faces`][pysen2sem.FrameResult]) and follow each face by its ``id`` --
the track id of the subject it belongs to. Every processed frame counts: a frame in
which a face is absent, or has no face mesh, is a gap for that face. A gap always
interrupts a blink, a movement estimate and a summary window rather than being bridged,
so frames skipped by ``Video(fps=...)`` subsampling are never mistaken for gaps. Times
are the frames' timestamps; a record without one, or out of capture order, is rejected.

The definitions -- blink rate, mouth movement and the window summary -- are those of the
project's face-analysis validation (see the face validation guide), and are
cross-checked against that implementation in ``tests/test_motion.py``.

Blinks can be detected with two methods, and both were scored with the same protocol on
MPEBlink (see the face validation guide). The default is the one with the better
result. ``method="adaptive"`` (default) reads a blink as a short dip below the open-eye
level of the same face, so it does not depend on the absolute eye aspect ratio of a
face, a head pose or a camera. ``method="threshold"`` is the rule of the thesis
validation, a run of frames below a fixed eye aspect ratio. It is kept so that those
results can be reproduced and compared.

The adaptive method also times each blink (onset, apex, offset, closing and opening
phase, peak velocities) and says how completely the eye closed.
[`eye_openness`][pysen2sem.signals.eye_openness] and
[`perclos`][pysen2sem.signals.perclos] put the eye aspect ratio of a face on a scale
from its own closed eye to its own open eye. These measures have no reference in the
validation databases. The face validation guide states what was checked and how the
frame rate limits them.

Two checks protect the measures above from inputs that look valid and are not. A face
that is cut by the image border (``quality["truncation"]`` of
[`FaceQuality`][pysen2sem.FaceQuality]) is left out of the eye openness and of the head
orientation series. [`head_orientation`][pysen2sem.signals.head_orientation] drops the
head angles that cannot belong to a visible face, those that describe a head turned
away from the camera, and those that jump away from their neighbours in time.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from .features import eye_aspect_ratio, iris_position, mouth_aspect_ratio

__all__ = ["face_feature_sequence", "detect_blinks", "blink_rate", "eye_openness", "perclos",
           "head_orientation", "mouth_movement", "face_window_summary"]


def _frames(data):
    """Return ``[(time, frame_index, faces)]`` for every frame, faces as a ``Result``.

    Blinks, movement and rates are computed from consecutive frames, so the records
    must be in capture order: timestamps and frame indices strictly increasing.
    """
    from ...results import Result

    frames = []
    for position, frame in enumerate(data):
        if isinstance(frame, dict):
            faces = frame.get("faces")
            faces = Result.from_dict(faces) if faces is not None else None
            index, time = frame.get("frame_id"), frame.get("timestamp")
        else:
            faces = frame.faces
            index, time = frame.meta.frame_index, frame.meta.timestamp
        if time is None or index is None:
            raise ValueError(
                f"Frame record {position} has no timestamp or frame index; face signals "
                f"are measured in seconds and need both (Video.run records them)."
            )
        time, index = float(time), int(index)
        if frames and not (time > frames[-1][0] and index > frames[-1][1]):
            raise ValueError(
                f"Frame record {position} (frame {index}, t={time:.3f}s) does not follow "
                f"frame {frames[-1][1]} (t={frames[-1][0]:.3f}s); face signals need the "
                f"frames in capture order, with increasing timestamps and frame indices."
            )
        frames.append((time, index, faces))
    return frames


def _frame_interval(frames):
    """Mean time between processed frames -- the processing rate's reciprocal."""
    if len(frames) < 2:
        return float("nan")
    return (frames[-1][0] - frames[0][0]) / (len(frames) - 1)


def _face_values(face):
    """The per-face measures, keyed like the table columns."""
    has_mesh = face.keypoints is not None
    ear = eye_aspect_ratio(face) if has_mesh else {}
    iris = (iris_position(face) if has_mesh and face.keypoints.architecture == "FACEMESH"
            else {})
    o, e, g = face.orientation or {}, face.expression or {}, face.gaze or {}
    q, r = face.quality or {}, face.regions or {}
    box = face.box if face.box is not None else [None] * 4
    vector = g.get("vector") or [None] * 3
    row = {
        "detection_id": face.id,
        "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
        "confidence": face.confidence,
        "yaw": o.get("yaw"), "pitch": o.get("pitch"), "roll": o.get("roll"),
        "ear_left": ear.get("left"), "ear_right": ear.get("right"), "ear": ear.get("mean"),
        "mar": mouth_aspect_ratio(face) if has_mesh else None,
        "iris_left_x": iris.get("left_x"), "iris_left_y": iris.get("left_y"),
        "iris_right_x": iris.get("right_x"), "iris_right_y": iris.get("right_y"),
        "iris_x": iris.get("x"), "iris_y": iris.get("y"),
        "expression": e.get("label"), "expression_confidence": e.get("confidence"),
        "valence": e.get("valence"), "arousal": e.get("arousal"),
        "gaze_pitch": g.get("pitch"), "gaze_yaw": g.get("yaw"),
        "gaze_x": vector[0], "gaze_y": vector[1], "gaze_z": vector[2],
        "brightness": q.get("brightness"), "sharpness": q.get("sharpness"),
        "area_ratio": q.get("area_ratio"), "truncation": q.get("truncation"),
        "skin_fraction": (r["fractions"].get("skin", 0.0) if r else None),
    }
    for label, score in (e.get("scores") or {}).items():
        row[f"expression_{label}"] = score
    return row


def face_feature_sequence(data):
    """Tabulate every face of a video run, one row per face per frame.

    Collects what the Video's face stages produced -- box, orientation, expression,
    gaze, quality, regions -- together with the landmark geometry
    ([`eye_aspect_ratio`][pysen2sem.signals.eye_aspect_ratio],
    [`mouth_aspect_ratio`][pysen2sem.signals.mouth_aspect_ratio],
    [`iris_position`][pysen2sem.signals.iris_position]) computed from each face's
    mesh. Measures a run did not produce are ``NaN`` / ``None``. For per-face windowed
    statistics use [`face_window_summary`][pysen2sem.signals.face_window_summary].

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): The output of
            [`Video.run`][pysen2sem.Video.run], or its serialized frame dicts. Face
            meshes are only in the dicts when they were saved with
            ``include_arrays=True``.

    Returns:
        pandas.DataFrame: Columns ``time`` (s), ``frame``, ``detection_id`` (the face's
            ``id``, ``None`` without a tracker), ``x1``..``y2`` (box, px),
            ``confidence``, ``yaw`` / ``pitch`` / ``roll`` (deg), ``ear_left`` /
            ``ear_right`` / ``ear``, ``mar``, ``iris_left_x`` .. ``iris_y`` (eye widths),
            ``expression`` / ``expression_confidence`` / ``expression_<class>``,
            ``valence`` / ``arousal``, ``gaze_pitch`` / ``gaze_yaw`` (deg), ``gaze_x`` /
            ``gaze_y`` / ``gaze_z``, ``brightness`` / ``sharpness`` / ``area_ratio`` /
            ``truncation``, ``skin_fraction``; rows in frame order.

    Raises:
        ValueError: If a frame record has no timestamp or frame index, or the records
            are not in capture order.

    Example:
        ```python
        import pysen2sem as s2s

        results = s2s.Video("clip.mp4", detector=s2s.Face(), tracker=s2s.Tracker(),
                           face_stages=[s2s.FaceLandmarks()]).run()
        df = s2s.signals.face_feature_sequence(results)
        df.groupby("detection_id").ear.describe()
        ```
    """
    rows = []
    for time, index, faces in _frames(data):
        for face in (faces or []):
            rows.append({"time": time, "frame": index, **_face_values(face)})
    df = pd.DataFrame(rows, columns=None if rows else ["time", "frame", "detection_id"])
    text = {"detection_id", "expression"}
    numeric = [c for c in df.columns if c not in text]
    df[numeric] = df[numeric].apply(pd.to_numeric)
    return df


def _track(frames, detection_id, value):
    """One face over every processed frame.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The frame times, ``value(face)`` per
            frame (``NaN`` where the face is absent or the value is ``None``), and
            whether the face was present in each frame.
    """
    values, present = np.full(len(frames), np.nan), np.zeros(len(frames), bool)
    for position, (time, _, faces) in enumerate(frames):
        matches = [f for f in (faces or []) if detection_id is None or f.id == detection_id]
        if detection_id is None and len(matches) > 1:
            ids = sorted({f.id for f in matches}, key=str)
            raise ValueError(
                f"Frame at t={time:.3f}s has {len(matches)} faces (ids {ids}); pass "
                f"detection_id to choose one. Faces get ids from a tracker."
            )
        if matches:
            present[position] = True
            v = value(matches[0])
            if v is not None:
                values[position] = float(v)
    return np.array([f[0] for f in frames]), values, present


def _mean_ear(face):
    return eye_aspect_ratio(face)["mean"] if face.keypoints is not None else None


def _mar(face):
    return mouth_aspect_ratio(face) if face.keypoints is not None else None


_MAX_TRUNCATION = 0.15           # FaceQuality.MAX_TRUNCATION: above it a face is cut by the border


def _whole_face(value, max_truncation):
    """``value`` for the faces that are whole in the frame.

    A face that is cut by the image border still gets a mesh and head angles, and they
    are wrong in a plausible way: a closed eye, a head turned backwards. When
    [`FaceQuality`][pysen2sem.FaceQuality] measured the face, a truncation above
    ``max_truncation`` makes the returned function give ``None``, which the series
    read as a frame without a measurement. Faces without a quality record pass.
    """
    if max_truncation is None:
        return value

    def checked(face):
        truncation = (face.quality or {}).get("truncation")
        if truncation is not None and truncation > max_truncation:
            return None
        return value(face)
    return checked


def _check_truncation(max_truncation):
    if max_truncation is not None and not 0 <= max_truncation <= 1:
        raise ValueError(f"max_truncation must be between 0 and 1, or None, got "
                         f"{max_truncation}.")


_BLINK_METHODS = ("adaptive", "threshold")
_MIN_DEPTH = 0.35                # adaptive method: smallest depth of a blink
_THRESHOLD = 0.22                # threshold method: EAR below which the eyes are closed
_MIN_CLOSED_FRAMES = 3           # threshold method: fewest closed frames of a blink

# Fixed settings of the adaptive blink detector. They were chosen on the validation
# split of MPEBlink together with ``_MIN_DEPTH`` (see the face validation guide). All of
# them are times or fractions, so they hold at any frame rate.
_OPEN_LEVEL_WINDOW = 1.0         # s, window of the running open-eye level
_OPEN_LEVEL_QUANTILE = 0.70      # the open-eye level is this quantile inside the window
_BLINK_SMOOTHING = 0.2           # s, Savitzky-Golay window (at least five frames)
_BLINK_BOUNDARY = 0.30           # part of the dip already travelled at onset and offset
_BLINK_DURATION = (0.10, 0.40)   # s, shortest and longest dip that counts as a blink
_BLINK_RETURN_WINDOW = 0.2       # s, EAR before and after the dip that is compared
_BLINK_RETURN = 0.3              # part of the dip the lower of the two sides must clear

# Timing of a blink. The detector smooths the closure over 0.2 s, which suits finding a
# dip and is too long for timing one: on simulated blinks it reads a closing phase of
# 50 ms as 90 ms. The timing is read from the same closure with a shorter smoothing, and
# without smoothing when that window holds fewer than five frames (under about 50 frames
# per second).
_TIMING_SMOOTHING = 0.07         # s, Savitzky-Golay window of the closure that is timed
_TIMING_COLUMNS = ("onset", "apex", "offset", "closing_time", "opening_time",
                   "closing_velocity", "opening_velocity")

# Scale of the eye openness of one face over a record: 0 at its closed eye, 1 at its
# open eye. The open level is a high quantile of its EAR. The closed level comes from
# its own blinks, because the EAR of a closed eye is not zero and differs between faces.
_OPEN_EYE_QUANTILE = 0.90        # the open-eye level is this quantile of the EAR
_CLOSED_EYE_QUANTILE = 0.10      # the closed-eye level is this quantile of the blink minima
_CLOSED_EYE_BLINKS = 3           # fewest blinks that give a closed-eye level
_PARTIAL_BLINK = 0.75            # a blink with a smaller amplitude is partial
_PERCLOS_CLOSED = 0.20           # openness below which the eye counts as closed (P80)


def _blink_settings(method, min_depth, threshold, min_closed_frames):
    """Check the blink arguments and fill in the defaults of the chosen method.

    Each method has its own settings. A setting of the other method is rejected instead
    of being ignored, so a call never runs a different method than its arguments say.

    Returns:
        tuple: ``(method, min_depth, threshold, min_closed_frames)`` with the defaults
            filled in.
    """
    if method not in _BLINK_METHODS:
        raise ValueError(f"method must be one of {_BLINK_METHODS}, got {method!r}.")
    if method == "adaptive" and (threshold is not None or min_closed_frames is not None):
        raise ValueError(
            "threshold and min_closed_frames are settings of method='threshold'; the "
            "default method='adaptive' has min_depth instead. Pass method='threshold' "
            "to use the fixed EAR threshold.")
    if method == "threshold" and min_depth is not None:
        raise ValueError("min_depth is a setting of method='adaptive'; "
                         "method='threshold' has threshold and min_closed_frames.")
    min_depth = _MIN_DEPTH if min_depth is None else min_depth
    threshold = _THRESHOLD if threshold is None else threshold
    min_closed_frames = _MIN_CLOSED_FRAMES if min_closed_frames is None else min_closed_frames
    if not 0 < min_depth < 1:
        raise ValueError(f"min_depth must be between 0 and 1, got {min_depth}.")
    if not threshold > 0:
        raise ValueError(f"threshold must be greater than zero, got {threshold}.")
    if int(min_closed_frames) != min_closed_frames or min_closed_frames < 1:
        raise ValueError(f"min_closed_frames must be an integer >= 1, got {min_closed_frames}.")
    return method, min_depth, threshold, int(min_closed_frames)


def _odd_frames(seconds, interval, minimum):
    """The odd number of frames closest to ``seconds``, at least ``minimum``."""
    return max(minimum, int(round(seconds / interval)) | 1)


def _closure(ear, interval):
    """``1 - EAR / open level`` per frame, not smoothed: 0 at the open-eye level, 1 at a
    zero EAR.

    The open-eye level is a running quantile of the face's own EAR, centred on each
    frame, so a face with narrow eyes, a turned head or a different camera gets its own
    reference. A frame without an EAR stays ``NaN``.
    """
    window = _odd_frames(_OPEN_LEVEL_WINDOW, interval, 5)
    level = (pd.Series(ear)
             .rolling(window, center=True, min_periods=max(3, window // 4))
             .quantile(_OPEN_LEVEL_QUANTILE)
             .to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        closure = 1.0 - ear / level
    closure[~np.isfinite(closure) | ~(level > 1e-6)] = np.nan
    return closure


def _smooth_closure(closure, frames):
    """A closure smoothed with a quadratic Savitzky-Golay filter over ``frames`` frames,
    which keeps the depth and the width of a dip better than a moving average. Gaps are
    bridged for the filter only and stay ``NaN``."""
    measured = np.isfinite(closure)
    if measured.sum() >= frames:
        index = np.arange(closure.size)
        filled = np.interp(index, index[measured], closure[measured])
        closure = np.where(measured, savgol_filter(filled, frames, 2), np.nan)
    return closure


def _relative_closure(ear, interval):
    """The closure in which blinks are detected: ``_closure`` smoothed over
    ``_BLINK_SMOOTHING`` seconds, at least five frames."""
    return _smooth_closure(_closure(ear, interval),
                           _odd_frames(_BLINK_SMOOTHING, interval, 5))


def _timing_closure(closure, interval):
    """The closure in which a detected blink is timed: ``_closure`` smoothed over
    ``_TIMING_SMOOTHING`` seconds, or not smoothed when that is under five frames."""
    frames = int(round(_TIMING_SMOOTHING / interval)) | 1
    return _smooth_closure(closure, frames) if frames >= 5 else closure


def _dip_edge(closure, apex, level, step):
    """Walk from the apex until the closure falls through ``level``.

    Returns:
        float: The fractional frame position of the crossing, found by linear
            interpolation between the two frames around it.
    """
    i = apex
    while 0 <= i + step < closure.size:
        here, there = closure[i], closure[i + step]
        if there <= level <= here:
            span = here - there
            return float(i + step * (0.0 if span < 1e-12 else (here - level) / span))
        if there > here and there > closure[apex]:
            break                                 # climbing into a neighbouring dip
        i += step
    return float(i)


def _peak_position(signal, peak):
    """Position of a maximum between frames: the vertex of the parabola through the
    sample ``peak`` and its two neighbours, at most half a frame away from it."""
    if peak <= 0 or peak >= signal.size - 1:
        return float(peak)
    before, here, after = signal[peak - 1], signal[peak], signal[peak + 1]
    curvature = before - 2.0 * here + after
    if not curvature < -1e-12:
        return float(peak)
    return float(peak + np.clip(0.5 * (before - after) / curvature, -0.5, 0.5))


def _blink_timing(times, fine, foot, onset, offset):
    """Timing of one detected dip, read from the lightly smoothed closure ``fine``.

    The dip was found between the frame positions ``onset`` and ``offset`` of the
    detection closure, above the level ``foot``. Its highest point in ``fine`` is the
    apex, refined between frames. The onset and the offset are the two crossings of the
    level where ``_BLINK_BOUNDARY`` of the way from the foot to the apex is travelled,
    interpolated between frames. The velocities are the largest rate of change of the
    closure in the closing and in the opening phase. A dip with a frame without an EAR
    next to it is not timed.

    Returns:
        dict: The ``_TIMING_COLUMNS``, times in seconds and velocities in open-eye
            levels per second, all ``NaN`` when the dip cannot be timed.
    """
    nothing = dict.fromkeys(_TIMING_COLUMNS, float("nan"))
    first, last = max(0, int(np.floor(onset))), min(fine.size - 1, int(np.ceil(offset)))
    if not np.isfinite(fine[first:last + 1]).all():
        return nothing
    apex = first + int(np.argmax(fine[first:last + 1]))
    height = fine[apex] - foot
    if not height > 0:
        return nothing
    filled = np.nan_to_num(fine, nan=0.0)
    level = foot + _BLINK_BOUNDARY * height
    start, end = _dip_edge(filled, apex, level, -1), _dip_edge(filled, apex, level, +1)
    first, last = max(0, int(np.floor(start))), min(fine.size - 1, int(np.ceil(end)))
    if last <= first or not np.isfinite(fine[first:last + 1]).all():
        return nothing
    position = np.arange(times.size, dtype=float)
    t_start, t_apex, t_end = np.interp([start, _peak_position(fine, apex), end],
                                       position, times)
    velocity = np.gradient(fine[first:last + 1], times[first:last + 1])
    return {"onset": float(t_start), "apex": float(t_apex), "offset": float(t_end),
            "closing_time": float(t_apex - t_start), "opening_time": float(t_end - t_apex),
            "closing_velocity": float(velocity[:apex - first + 1].max()),
            "opening_velocity": float(-velocity[apex - first:].min())}


def _eye_reopens(ear, first, last, margin):
    """Whether the EAR is clearly higher on both sides of the dip ``first .. last``.

    A blink closes and reopens. When the EAR changes level and stays there -- the eyes
    close and remain closed, or the head turns quickly -- the running open-eye level
    lags for a moment and the change looks like a dip. Such a change has one side at
    the level of the dip, so it is rejected: the lower side must clear at least
    ``_BLINK_RETURN`` of the height that the higher side has above the deepest point.
    A dip with no measured frame on one side cannot be confirmed and is rejected too.
    """
    before = ear[max(0, first - margin):first]
    after = ear[last + 1:last + 1 + margin]
    before, after = before[np.isfinite(before)], after[np.isfinite(after)]
    if before.size == 0 or after.size == 0:
        return False
    lowest = ear[first:last + 1].min()
    sides = sorted((float(np.median(before)), float(np.median(after))))
    return sides[0] - lowest >= _BLINK_RETURN * (sides[1] - lowest)


def _adaptive_blink_events(times, ear, interval, min_depth):
    """Blinks as dips below the open-eye level, as
    ``(start, end, duration, min_ear, end_index, depth, timing)``.

    ``start`` is the time of the first frame of the dip and ``end`` the time of the
    first frame after it, as for the threshold rule. ``depth`` is the depth of the dip
    as a fraction of the open-eye level. ``timing`` is the dict of ``_blink_timing``. A
    dip that holds a frame without an EAR, or whose EAR does not return on both sides,
    is not a blink.
    """
    if ear.size < 5 or not (np.isfinite(interval) and interval > 0):
        return []
    measured = np.isfinite(ear)
    raw = _closure(ear, interval)
    closure = np.nan_to_num(
        _smooth_closure(raw, _odd_frames(_BLINK_SMOOTHING, interval, 5)), nan=0.0)
    fine = _timing_closure(raw, interval)
    shortest, longest = _BLINK_DURATION
    margin = max(2, int(round(_BLINK_RETURN_WINDOW / interval)))
    peaks, properties = find_peaks(closure, prominence=min_depth,
                                   width=(None, max(2.0, longest / interval)))
    events, taken = [], np.zeros(ear.size, dtype=bool)
    deepest_first = np.argsort(-properties["prominences"], kind="stable")
    for apex, depth in zip(peaks[deepest_first], properties["prominences"][deepest_first]):
        level = closure[apex] - (1.0 - _BLINK_BOUNDARY) * depth
        onset = _dip_edge(closure, int(apex), level, -1)
        offset = _dip_edge(closure, int(apex), level, +1)
        if not shortest <= (offset - onset) * interval <= longest:
            continue
        first, last = int(np.floor(onset + 0.5)), int(np.floor(offset + 0.5))
        if not measured[first:last + 1].all():       # a gap never bridges a blink
            continue
        if not _eye_reopens(ear, first, last, margin):
            continue
        if taken[first:last + 1].any():              # two dips never share a frame:
            continue                                 # the deeper one keeps it
        taken[first:last + 1] = True
        reopening = last + 1                         # exists, the eye was seen to reopen
        events.append((times[first], times[reopening], times[reopening] - times[first],
                       float(ear[first:last + 1].min()), reopening, float(depth),
                       _blink_timing(times, fine, closure[apex] - depth, onset, offset)))
    return sorted(events, key=lambda event: event[0])


def _blinks(frames, times, ear, settings):
    """The blink events of one EAR series with the settings of ``_blink_settings``, as
    ``(start, end, duration, min_ear, end_index, depth, timing)``. The threshold rule
    measures no depth and no timing, so they are ``NaN`` and an empty dict there."""
    method, min_depth, threshold, min_closed_frames = settings
    if method == "adaptive":
        return _adaptive_blink_events(times, ear, _frame_interval(frames), min_depth)
    return [event + (float("nan"), {})
            for event in _blink_events(times, ear, threshold, min_closed_frames)]


def _eye_levels(ear, events, open_level=None, closed_level=None):
    """The open-eye and the closed-eye level of one face over a record.

    A level that is given is kept. The open level is otherwise the
    ``_OPEN_EYE_QUANTILE`` quantile of the measured EAR. The closed level is the
    ``_CLOSED_EYE_QUANTILE`` quantile of the lowest EAR of the blinks in ``events``, so
    it leans on the most complete blinks of the face. With fewer than
    ``_CLOSED_EYE_BLINKS`` blinks there is no evidence of what the closed eye of this
    face looks like, and the level is ``NaN``.
    """
    measured = ear[np.isfinite(ear)]
    if open_level is None:
        open_level = (float(np.quantile(measured, _OPEN_EYE_QUANTILE)) if measured.size
                      else float("nan"))
    if closed_level is None:
        minima = [event[3] for event in events]
        closed_level = (float(np.quantile(minima, _CLOSED_EYE_QUANTILE))
                        if len(minima) >= _CLOSED_EYE_BLINKS else float("nan"))
    return float(open_level), float(closed_level)


def _openness(ear, open_level, closed_level):
    """``ear`` on the scale 0 (closed level) to 1 (open level), not below 0. ``NaN``
    where the EAR is missing, and everywhere when the two levels do not make a scale."""
    span = open_level - closed_level
    if not (np.isfinite(span) and span > 1e-6):
        return np.full(np.shape(ear), np.nan)
    return np.clip((np.asarray(ear, float) - closed_level) / span, 0.0, None)


def _blink_events(times, ear, threshold, min_closed_frames):
    """Blinks in an EAR series (``NaN`` = gap), as ``(start, end, duration, min_ear, end_index)``."""
    events, closed_start = [], None
    for i, value in enumerate(ear):
        if np.isnan(value):                 # a gap never bridges a closure
            closed_start = None
        elif value < threshold:
            closed_start = i if closed_start is None else closed_start
        else:
            if closed_start is not None and i - closed_start >= min_closed_frames:
                events.append((times[closed_start], times[i], times[i] - times[closed_start],
                               float(ear[closed_start:i].min()), i))
            closed_start = None
    return events


def detect_blinks(data, detection_id=None, *, method="adaptive", min_depth=None,
                  threshold=None, min_closed_frames=None):
    """Detect the blinks of one face from its eye-aspect-ratio series.

    Both methods read the mean EAR of the face per frame (Soukupová & Čech, CVWW 2016).
    They were scored with the same protocol on MPEBlink, and the default is the method
    with the better result: on the test split ``"adaptive"`` reached an F1 of 0.49
    (precision 0.66, recall 0.38) and ``"threshold"`` 0.29 (0.32, 0.26). See the face
    validation guide for the protocol and the limits of both.

    ``method="adaptive"`` (default): a blink is a short dip of the EAR below the
    open-eye level of the same face. The open-eye level is the running 70 % quantile of
    the EAR over one second, and the closure is the fraction of that level the EAR has
    lost. A dip is a blink when it is at least ``min_depth`` deep, lasts between 0.1 and
    0.4 s (measured where the eye has travelled 30 % of the way into the dip), and the
    eye reopens: the EAR is clearly higher on both sides of the dip. Because the
    reference is the face's own open eye, no threshold has to be tuned per person, head
    pose or camera. A closure longer than 0.4 s, and eyes that close and stay closed,
    are not counted as blinks.

    ``method="threshold"``: a blink is at least ``min_closed_frames`` consecutive frames
    with mean EAR below ``threshold``, counted when the eye reopens. The duration runs
    from the first closed frame to the reopening frame. This is the rule of the thesis
    validation, with its calibrated settings ``threshold=0.22`` and
    ``min_closed_frames=3``. The EAR depends on the face and the viewing angle, so this
    method needs ``threshold`` tuned per camera setup. Use it to reproduce or compare
    with those results.

    With either method a gap -- a frame without the face or without its mesh --
    interrupts a blink, which is then not counted.

    The adaptive method also times each blink and says how completely the eye closed.
    The timing is read from the closure with a short smoothing (0.07 s, none under
    about 50 frames per second), and its positions are interpolated between frames.
    These columns have no reference in MPEBlink, and the frame rate limits them: at 30
    frames per second a closing phase is one or two frames long. On simulated blinks
    with a closing phase of 50 ms the closing time is read about 10 to 20 ms too long
    at 24 to 30 frames per second and the closing velocity about 20 % too low. From 60
    frames per second the errors are about 5 to 10 ms and 10 %. ``closing_time`` plus
    ``opening_time`` is shorter than ``duration``: the first is measured at 30 % of the
    dip on a lightly smoothed signal, the second counts the frames of the event and is
    the one that was compared with the annotated blinks. See the face validation guide.

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): A Video run whose face
            stages included [`FaceLandmarks`][pysen2sem.FaceLandmarks].
        detection_id (int, optional): The face to analyse. Defaults to ``None``, which
            is valid only when every frame has at most one face.
        method (str, optional): ``"adaptive"`` or ``"threshold"``. Defaults to
            ``"adaptive"``.
        min_depth (float, optional): Smallest depth of a dip, as a fraction of the
            open-eye level, between 0 and 1. Only for ``method="adaptive"``. Defaults
            to ``None``, which means ``0.35``.
        threshold (float, optional): Mean EAR below which the eyes count as closed.
            Only for ``method="threshold"``. Defaults to ``None``, which means ``0.22``.
        min_closed_frames (int, optional): Fewest consecutive closed frames that make
            a blink. Only for ``method="threshold"``. Defaults to ``None``, which means
            ``3``.

    Returns:
        pandas.DataFrame: One row per blink, in time order. The event: ``start`` and
            ``end`` (s), ``duration`` (s), ``min_ear`` (the lowest EAR of the blink)
            and ``depth`` (the depth of the dip as a fraction of the open-eye level).
            ``start`` is the first frame of the blink and ``end`` the first frame after
            it. The timing, between frames: ``onset``, ``apex`` and ``offset`` (s),
            where the onset and the offset are the points at which the closure is at
            30 % of the dip, on the way down and on the way back, ``closing_time``
            (onset to apex, s), ``opening_time`` (apex to offset, s), ``closing_velocity`` and
            ``opening_velocity`` (the peak rate of change of the closure, in open-eye
            levels per second). The completeness: ``amplitude``, how far the eye closed
            on the scale of [`eye_openness`][pysen2sem.signals.eye_openness] (1 when it
            closed as far as the deepest blinks of this face), and ``partial``, ``True``
            when the amplitude is under 0.75. Both need at least three blinks of the
            face and are missing otherwise. Every column after ``min_ear`` is missing
            with ``method="threshold"``, which measures none of them, and the timing of
            a blink next to a frame without an EAR is missing too.

    Raises:
        ValueError: If ``detection_id`` is ``None`` but a frame holds several faces, a
            frame record has no timestamp, the records are not in capture order, a
            setting is out of range, or a setting of the other method is passed.

    Example:
        ```python
        blinks = s2s.signals.detect_blinks(results, detection_id=1)
        print(len(blinks), blinks.duration.mean())
        print(blinks.closing_time.median(), blinks.opening_time.median())
        print(blinks.partial.mean())                 # share of partial blinks

        # The fixed EAR threshold of the thesis validation, for comparison:
        reference = s2s.signals.detect_blinks(results, detection_id=1, method="threshold")
        ```
    """
    settings = _blink_settings(method, min_depth, threshold, min_closed_frames)
    frames = _frames(data)
    times, ear, _ = _track(frames, detection_id, _mean_ear)
    events = _blinks(frames, times, ear, settings)
    table = pd.DataFrame(
        [event[:4] + (event[5],) + tuple(event[6].get(name, np.nan) for name in _TIMING_COLUMNS)
         for event in events],
        columns=["start", "end", "duration", "min_ear", "depth", *_TIMING_COLUMNS]
    ).astype(float)
    amplitude = np.full(len(table), np.nan)
    if settings[0] == "adaptive":
        open_level, closed_level = _eye_levels(ear, events)
        amplitude = np.clip(1.0 - _openness(table.min_ear.to_numpy(float), open_level,
                                            closed_level), 0.0, 1.0)
    table["amplitude"] = amplitude
    table["partial"] = pd.array([None if np.isnan(a) else bool(a < _PARTIAL_BLINK)
                                 for a in amplitude], dtype="boolean")
    return table


def blink_rate(data, detection_id=None, *, method="adaptive", min_depth=None,
               threshold=None, min_closed_frames=None):
    """Blinks per minute of one face over the time it was present.

    The rate divides the blinks of
    [`detect_blinks`][pysen2sem.signals.detect_blinks] by the time the face was in
    view -- its frames times the mean processing interval -- including frames where its
    mesh was not found. Frames without the face do not count.

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): As for
            [`detect_blinks`][pysen2sem.signals.detect_blinks].
        detection_id (int, optional): The face to analyse. Defaults to ``None``.
        method (str, optional): Blink method, ``"adaptive"`` or ``"threshold"``, as for
            ``detect_blinks``. Defaults to ``"adaptive"``.
        min_depth (float, optional): Setting of ``method="adaptive"``, as for
            ``detect_blinks``. Defaults to ``None`` (``0.35``).
        threshold (float, optional): Setting of ``method="threshold"``, as for
            ``detect_blinks``. Defaults to ``None`` (``0.22``).
        min_closed_frames (int, optional): Setting of ``method="threshold"``, as for
            ``detect_blinks``. Defaults to ``None`` (``3``).

    Returns:
        float: Blinks per minute, or ``NaN`` when the run has fewer than two frames or
            the face was never present.

    Raises:
        ValueError: As for [`detect_blinks`][pysen2sem.signals.detect_blinks].

    Example:
        ```python
        rate = s2s.signals.blink_rate(results, detection_id=1)   # e.g. 17.2
        ```
    """
    settings = _blink_settings(method, min_depth, threshold, min_closed_frames)
    frames = _frames(data)
    times, ear, present = _track(frames, detection_id, _mean_ear)
    observed = present.sum() * _frame_interval(frames)
    if not observed > 0:
        return float("nan")
    return len(_blinks(frames, times, ear, settings)) / (observed / 60.0)


def _check_levels(open_level, closed_level):
    for name, level in (("open_level", open_level), ("closed_level", closed_level)):
        if level is not None and not level > 0:
            raise ValueError(f"{name} must be greater than zero, got {level}.")
    if open_level is not None and closed_level is not None and not open_level > closed_level:
        raise ValueError(f"open_level must be greater than closed_level, got "
                         f"{open_level} and {closed_level}.")


def eye_openness(data, detection_id=None, *, open_level=None, closed_level=None,
                 max_truncation=_MAX_TRUNCATION):
    """Eye openness of one face per frame, from its own closed eye (0) to its own open eye (1).

    The eye aspect ratio of a closed eye is not zero, and both the open and the closed
    value differ between faces, so the EAR is not a scale by itself. The openness puts
    the mean EAR of the face between two levels of the same face over the record:

    - the open level, the 90 % quantile of its EAR.
    - the closed level, the 10 % quantile of the lowest EAR of its own blinks, as
      [`detect_blinks`][pysen2sem.signals.detect_blinks] finds them with the default
      method. It needs at least three blinks. Without them the closed eye of this face
      was not seen, the scale is not known, and the openness is ``NaN``.

    Pass the levels of a face when you know them, for example from a calibration
    recording with open and with closed eyes.

    The scale has limits that the EAR sets. Looking down lowers the EAR and reads as a
    partly closed eye. The levels are fixed for the whole record, so a change of
    posture that lasts shifts the openness. A face whose blinks are all partial gets a
    closed level that is too high. The openness was not compared with a reference
    measurement of the eyelid.

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): A Video run whose face
            stages included [`FaceLandmarks`][pysen2sem.FaceLandmarks].
        detection_id (int, optional): The face to analyse. Defaults to ``None``, which
            is valid only when every frame has at most one face.
        open_level (float, optional): EAR of the open eye of this face. Defaults to
            ``None``, which estimates it from the record.
        closed_level (float, optional): EAR of the closed eye of this face. Defaults to
            ``None``, which estimates it from the blinks of the record.
        max_truncation (float, optional): A face with a larger
            ``quality["truncation"]`` is cut by the image border and is not measured.
            It has an effect only when the run included
            [`FaceQuality`][pysen2sem.FaceQuality]. ``None`` keeps every face. Defaults
            to ``0.15``.

    Returns:
        pandas.DataFrame: One row per processed frame with ``time`` (s), ``ear``,
            ``openness`` (0 at the closed level, 1 at the open level, above 1 when the
            eye is wider than its open level), and the two levels of the scale,
            ``open_level`` and ``closed_level``, repeated in every row. ``ear`` and
            ``openness`` are ``NaN`` where the face, its mesh or the scale is missing.

    Raises:
        ValueError: If ``detection_id`` is ``None`` but a frame holds several faces, a
            frame record has no timestamp, the records are not in capture order, or a
            level or ``max_truncation`` is out of range.

    Example:
        ```python
        eye = s2s.signals.eye_openness(results, detection_id=1)
        eye.plot(x="time", y="openness")

        # Share of the last 60 s with the eye at least 80 % closed, per frame:
        closed = (eye.openness < 0.2).where(eye.openness.notna())
        frames = int(60 / eye.time.diff().median())
        sliding = closed.rolling(frames, min_periods=frames // 2).mean()
        ```
    """
    _check_levels(open_level, closed_level)
    _check_truncation(max_truncation)
    frames = _frames(data)
    times, ear, _ = _track(frames, detection_id, _whole_face(_mean_ear, max_truncation))
    events = ([] if closed_level is not None else
              _adaptive_blink_events(times, ear, _frame_interval(frames), _MIN_DEPTH))
    open_level, closed_level = _eye_levels(ear, events, open_level, closed_level)
    return pd.DataFrame({"time": times, "ear": ear,
                         "openness": _openness(ear, open_level, closed_level),
                         "open_level": open_level, "closed_level": closed_level})


def perclos(data, detection_id=None, *, closed_below=_PERCLOS_CLOSED, include_blinks=True,
            open_level=None, closed_level=None, max_truncation=_MAX_TRUNCATION):
    """Share of the measured time in which the eyes of one face are closed (PERCLOS).

    PERCLOS is the percentage of eyelid closure over time (Wierwille et al., 1994, and
    Dinges and Grace, 1998). In its usual form, P80, the eye counts as closed when it is
    at least 80 % closed. Here that is an
    [`eye_openness`][pysen2sem.signals.eye_openness] below ``closed_below`` (0.2), and
    the share is taken over the frames with a measured openness.

    The measure was defined for slow closures of the eyelid and not for blinks. By
    default every closed frame counts, which is the simplest reading and does not depend
    on the blink detector. ``include_blinks=False`` leaves the frames of the detected
    blinks out of the closed time, which is closer to the definition. The blink
    detector misses blinks, so some of them remain in the result.

    It is a descriptive statistic of the record. It is not a verdict on drowsiness or
    attention, and it was not compared with a reference measurement. It inherits the
    limits of the openness scale: looking down reads as a partly closed eye, and a face
    with fewer than three detected blinks has no scale, so the result is ``NaN``. On
    unconstrained video these limits dominate the result (see the face validation
    guide). Use it on a face that looks towards the camera and whose eyes are at least
    about 40 pixels wide.

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): As for
            [`eye_openness`][pysen2sem.signals.eye_openness].
        detection_id (int, optional): The face to analyse. Defaults to ``None``.
        closed_below (float, optional): Openness below which the eye counts as closed,
            between 0 and 1. Defaults to ``0.2``.
        include_blinks (bool, optional): Count the closed frames of the blinks that
            [`detect_blinks`][pysen2sem.signals.detect_blinks] finds with its default
            method. Defaults to ``True``.
        open_level (float, optional): As for ``eye_openness``. Defaults to ``None``.
        closed_level (float, optional): As for ``eye_openness``. Defaults to ``None``.
        max_truncation (float, optional): As for ``eye_openness``. Defaults to ``0.15``.

    Returns:
        float: A share between 0 and 1, or ``NaN`` when no frame has an openness.

    Raises:
        ValueError: As for [`eye_openness`][pysen2sem.signals.eye_openness], or if
            ``closed_below`` is out of range.

    Example:
        ```python
        share = s2s.signals.perclos(results, detection_id=1)      # e.g. 0.04
        slow = s2s.signals.perclos(results, detection_id=1, include_blinks=False)
        ```
    """
    if not 0 < closed_below < 1:
        raise ValueError(f"closed_below must be between 0 and 1, got {closed_below}.")
    _check_levels(open_level, closed_level)
    _check_truncation(max_truncation)
    frames = _frames(data)
    times, ear, _ = _track(frames, detection_id, _whole_face(_mean_ear, max_truncation))
    events = _adaptive_blink_events(times, ear, _frame_interval(frames), _MIN_DEPTH)
    open_level, closed_level = _eye_levels(ear, events, open_level, closed_level)
    openness = _openness(ear, open_level, closed_level)
    measured = np.isfinite(openness)
    if not measured.any():
        return float("nan")
    closed = measured & (np.nan_to_num(openness, nan=1.0) < closed_below)
    if not include_blinks:
        for event in events:
            closed[(times >= event[0] - 1e-9) & (times < event[1] - 1e-9)] = False
    return float(closed.sum() / measured.sum())


_POSE_WINDOW = 0.3               # s, neighbourhood a head angle is compared with
_POSE_MAX_DEVIATION = 35.0       # deg, largest distance from the median of that neighbourhood
_POSE_MAX_TURN = 90.0            # deg, largest angle between the face direction and the camera


def _turn(yaw, pitch):
    """Angle in degrees between the direction a face points to and the camera axis.

    0 for a face that looks into the camera, 90 for a profile, above 90 for a head that
    is seen from behind. It is the same for the two sets of angles that describe one
    rotation: (yaw, pitch, roll) and (180 - yaw, pitch - 180, roll - 180).
    """
    cosine = np.cos(np.radians(yaw)) * np.cos(np.radians(pitch))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _pose_outliers(times, angles, valid, max_deviation, window):
    """Samples of ``angles`` (N, 3) that stand away from their neighbours in time.

    Each valid sample is compared with the median of the valid samples within half a
    ``window`` on each side, itself included. The differences are taken on the circle,
    so -179 and 179 degrees are two degrees apart. A sample is an outlier when one of
    its three angles is more than ``max_deviation`` from that median. With fewer than
    three samples in the neighbourhood there is nothing to compare with, and the sample
    is kept.
    """
    rejected = np.zeros(times.size, dtype=bool)
    index = np.flatnonzero(valid)
    at = times[index]
    first = np.searchsorted(at, at - window / 2.0 - 1e-9, side="left")
    after = np.searchsorted(at, at + window / 2.0 + 1e-9, side="right")
    for n, i in enumerate(index):
        near = index[first[n]:after[n]]
        if near.size < 3:
            continue
        difference = (angles[near] - angles[i] + 180.0) % 360.0 - 180.0
        rejected[i] = bool(np.abs(np.median(difference, axis=0)).max() > max_deviation)
    return rejected


def head_orientation(data, detection_id=None, *, max_turn=_POSE_MAX_TURN,
                     max_deviation=_POSE_MAX_DEVIATION, window=_POSE_WINDOW,
                     max_truncation=_MAX_TRUNCATION):
    """Head angles of one face over time, without the samples that cannot be true.

    A head orientation model reads every face crop it is given, and on a small, blurred
    or cut face it can return angles that nothing marks as wrong. Three checks remove
    the samples that cannot belong to a visible, moving head:

    - **Turned away.** [`FaceOrientation`][pysen2sem.FaceOrientation] covers the full
      circle, so it can describe a head seen from behind. It returns the yaw within
      -90 to 90 degrees, and such a head therefore appears with a pitch and a roll near
      180 degrees, for example ``(yaw 9, pitch 175, roll 173)``, which is the same
      rotation as ``(yaw 171, pitch -5, roll -7)``. A face that a face detector found
      cannot be turned away from the camera, so a sample is dropped when the angle
      between the face direction and the camera axis, ``turn``, is above ``max_turn``.
      In the example videos of the project this is the reading of every face under
      about 50 pixels.
    - **Cut by the border.** A face with more than ``max_truncation`` of its window
      outside the frame is left out (see [`FaceQuality`][pysen2sem.FaceQuality]).
    - **Jump.** A head does not turn tens of degrees between two frames and back. A
      sample is dropped when one of its angles is more than ``max_deviation`` away from
      the median of its neighbours in time. The median of a steady turn is the sample
      itself, so a fast head movement is kept.

    The jump check finds single wrong samples and short runs of them. When more than
    half of the samples in the neighbourhood are wrong, the median is wrong too. None
    of the checks measures the accuracy of the angles that are kept (see the face
    validation guide for the error of ``FaceOrientation`` on AFLW).

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): A Video run whose face
            stages included [`FaceOrientation`][pysen2sem.FaceOrientation].
        detection_id (int, optional): The face to analyse. Defaults to ``None``, which
            is valid only when every frame has at most one face.
        max_turn (float, optional): Largest angle between the face direction and the
            camera axis, in degrees, up to 180. ``None`` keeps every sample, which is
            what a run on head boxes that include the back of the head needs. Defaults
            to ``90.0``.
        max_deviation (float, optional): Largest distance of an angle from the median of
            its neighbourhood, in degrees. ``None`` skips the jump check. Defaults to
            ``35.0``.
        window (float, optional): Length of the neighbourhood in seconds, centred on the
            sample. Defaults to ``0.3``.
        max_truncation (float, optional): A face with a larger
            ``quality["truncation"]`` is cut by the image border and its angles are not
            used. It has an effect only when the run included
            [`FaceQuality`][pysen2sem.FaceQuality]. ``None`` keeps every face. Defaults
            to ``0.15``.

    Returns:
        pandas.DataFrame: One row per processed frame with ``time`` (s), ``yaw``,
            ``pitch`` and ``roll`` (deg), ``turn`` (deg, the angle between the face
            direction and the camera axis: 0 for a face that looks into the camera, 90
            for a profile) and ``rejected`` (``True`` where a sample existed and the
            turn or the jump check dropped it). The angles and ``turn`` are ``NaN``
            where the face or its orientation is missing, the face is cut, or the
            sample was dropped.

    Raises:
        ValueError: If ``detection_id`` is ``None`` but a frame holds several faces, a
            frame record has no timestamp, the records are not in capture order, or a
            setting is out of range.

    Example:
        ```python
        pose = s2s.signals.head_orientation(results, detection_id=1)
        print(pose.rejected.mean())                  # share of the samples that were dropped
        pose.plot(x="time", y=["yaw", "pitch", "roll"])
        frontal = pose.turn < 30                     # frames in which the face looks at the camera
        ```
    """
    if max_turn is not None and not 0 < max_turn <= 180:
        raise ValueError(f"max_turn must be between 0 and 180, or None, got {max_turn}.")
    if max_deviation is not None and not max_deviation > 0:
        raise ValueError(f"max_deviation must be greater than zero, or None, got "
                         f"{max_deviation}.")
    if not window > 0:
        raise ValueError(f"window must be greater than zero, got {window}.")
    _check_truncation(max_truncation)
    frames = _frames(data)
    columns = {}
    for name in ("yaw", "pitch", "roll"):
        times, columns[name], _ = _track(
            frames, detection_id,
            _whole_face(lambda face, name=name: (face.orientation or {}).get(name),
                        max_truncation))
    angles = np.column_stack([columns[name] for name in ("yaw", "pitch", "roll")])
    valid = np.isfinite(angles).all(axis=1)
    turn = np.full(times.size, np.nan)
    turn[valid] = _turn(angles[valid, 0], angles[valid, 1])
    rejected = np.zeros(times.size, dtype=bool)
    if max_turn is not None:
        rejected = valid & (turn > max_turn)
    if max_deviation is not None:
        rejected |= _pose_outliers(times, angles, valid & ~rejected, max_deviation, window)
    angles[~valid | rejected] = np.nan
    turn[~valid | rejected] = np.nan
    return pd.DataFrame({"time": times, "yaw": angles[:, 0], "pitch": angles[:, 1],
                         "roll": angles[:, 2], "turn": turn, "rejected": rejected})


def _movement(times, mar):
    """|MAR_t - MAR_prev| and its rate, restarting at 0 after every gap."""
    movement, velocity = np.full(mar.size, np.nan), np.full(mar.size, np.nan)
    previous = None
    for i, value in enumerate(mar):
        if np.isnan(value):
            previous = None
            continue
        if previous is None:
            movement[i] = velocity[i] = 0.0
        else:
            movement[i] = abs(value - mar[previous])
            velocity[i] = movement[i] / (times[i] - times[previous])
        previous = i
    return movement, velocity


def mouth_movement(data, detection_id=None):
    """Frame-to-frame movement of one face's mouth.

    The movement is the absolute change of the
    [`mouth_aspect_ratio`][pysen2sem.signals.mouth_aspect_ratio] since the previous
    frame, and the velocity that change divided by the time between the two frames. The
    first frame after a gap has movement and velocity ``0``. These are the measures
    validated on FELT / RAVDESS speech (see the face validation guide).

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): A Video run whose face
            stages included [`FaceLandmarks`][pysen2sem.FaceLandmarks].
        detection_id (int, optional): The face to analyse. Defaults to ``None``, which
            is valid only when every frame has at most one face.

    Returns:
        pandas.DataFrame: One row per processed frame with ``time`` (s), ``mar``,
            ``mar_movement`` (MAR units) and ``mar_velocity`` (MAR units per second);
            ``NaN`` where the face or its mesh is missing.

    Raises:
        ValueError: If ``detection_id`` is ``None`` but a frame holds several faces, a
            frame record has no timestamp, or the records are not in capture order.

    Example:
        ```python
        motion = s2s.signals.mouth_movement(results, detection_id=1)
        speaking = motion.mar_velocity.rolling(15).mean() > 0.5
        ```
    """
    times, mar, _ = _track(_frames(data), detection_id, _mar)
    movement, velocity = _movement(times, mar)
    return pd.DataFrame({"time": times, "mar": mar, "mar_movement": movement,
                         "mar_velocity": velocity})


# Measures summarised per window: column -> per-face value.
_SUMMARISED = ("yaw", "pitch", "roll", "ear", "iris_x", "iris_y", "mar", "mar_movement",
               "brightness", "sharpness", "area_ratio")


def face_window_summary(data, window=5.0, *, method="adaptive", min_depth=None,
                        threshold=None, min_closed_frames=None):
    """Sliding-window statistics of every face, one row per face per frame.

    For each face and frame, summarises the face's last ``window`` seconds of
    observations -- the most recent ``round(window / interval)`` frames in which it
    was present, restarting whenever it leaves the view -- with the mean, standard
    deviation (population), minimum and maximum of each measure, the number of blinks
    that ended in the window, and the most frequent expression. Frames without a
    measure (e.g. no mesh) are skipped for that measure only. This is the temporal
    aggregation of the project's face-analysis validation (see the face validation
    guide). The blinks are those of
    [`detect_blinks`][pysen2sem.signals.detect_blinks] with the same method and
    settings.

    Args:
        data (VideoResults | Iterable[FrameResult] | list[dict]): A Video run with face
            stages.
        window (float, optional): Window length in seconds. Defaults to ``5.0``.
        method (str, optional): Blink method, ``"adaptive"`` or ``"threshold"``, as for
            ``detect_blinks``. Defaults to ``"adaptive"``.
        min_depth (float, optional): Setting of ``method="adaptive"``, as for
            ``detect_blinks``. Defaults to ``None`` (``0.35``).
        threshold (float, optional): Setting of ``method="threshold"``, as for
            ``detect_blinks``. Defaults to ``None`` (``0.22``).
        min_closed_frames (int, optional): Setting of ``method="threshold"``, as for
            ``detect_blinks``. Defaults to ``None`` (``3``).

    Returns:
        pandas.DataFrame: Columns ``time`` (s), ``frame``, ``detection_id``,
            ``window_frames``, ``window_sec``, ``<measure>_mean`` / ``_std`` / ``_min``
            / ``_max`` for yaw, pitch, roll, ear, iris_x, iris_y, mar, mar_movement,
            brightness, sharpness and area_ratio (``NaN`` when the window has none),
            ``blink_events`` and ``dominant_expression``. Faces without an ``id`` are
            not summarised.

    Raises:
        ValueError: If ``window`` or a blink setting is out of range, a setting of the
            other blink method is passed, a frame record has no timestamp, or the
            records are not in capture order.

    Example:
        ```python
        summary = s2s.signals.face_window_summary(results, window=5.0)
        summary[summary.detection_id == 1][["time", "ear_mean", "blink_events"]]
        ```
    """
    if not window > 0:
        raise ValueError(f"window must be greater than zero, got {window}.")
    settings = _blink_settings(method, min_depth, threshold, min_closed_frames)
    frames = _frames(data)
    interval = _frame_interval(frames)
    size = max(1, int(round(window / interval))) if np.isfinite(interval) else 1
    ids = sorted({f.id for _, _, faces in frames for f in (faces or []) if f.id is not None},
                 key=str)

    rows = []
    for rank, face_id in enumerate(ids):
        times, ear, present = _track(frames, face_id, _mean_ear)
        _, mar, _ = _track(frames, face_id, _mar)
        movement, _ = _movement(times, mar)
        ended = np.zeros(len(frames), bool)
        for event in _blinks(frames, times, ear, settings):
            ended[event[4]] = True
        by_frame = [next((f for f in (faces or []) if f.id == face_id), None)
                    for _, _, faces in frames]

        buffer = []
        for position, (time, index, _) in enumerate(frames):
            face = by_frame[position]
            if face is None:          # the face left the view: restart its window
                buffer = []
                continue
            values = _face_values(face)
            values["mar_movement"] = None if np.isnan(movement[position]) else movement[position]
            values["blink"] = bool(ended[position])
            buffer = (buffer + [values])[-size:]
            row = {"_rank": rank, "time": time, "frame": index, "detection_id": face_id,
                   "window_frames": len(buffer), "window_sec": len(buffer) * interval}
            for name in _SUMMARISED:
                series = np.array([v[name] for v in buffer if v[name] is not None], float)
                series = series[np.isfinite(series)]
                row.update({f"{name}_mean": series.mean() if series.size else np.nan,
                            f"{name}_std": series.std() if series.size else np.nan,
                            f"{name}_min": series.min() if series.size else np.nan,
                            f"{name}_max": series.max() if series.size else np.nan})
            row["blink_events"] = sum(v["blink"] for v in buffer)
            labels = [v["expression"] for v in buffer if v["expression"] is not None]
            row["dominant_expression"] = Counter(labels).most_common(1)[0][0] if labels else None
            rows.append(row)
    if not rows:
        return pd.DataFrame(rows)
    table = pd.DataFrame(rows).sort_values(["frame", "_rank"], kind="stable")
    return table.drop(columns="_rank").reset_index(drop=True)
