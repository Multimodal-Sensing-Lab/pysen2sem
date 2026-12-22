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
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from .features import eye_aspect_ratio, iris_position, mouth_aspect_ratio

__all__ = ["face_feature_sequence", "detect_blinks", "blink_rate", "mouth_movement",
           "face_window_summary"]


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
        "area_ratio": q.get("area_ratio"),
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
            ``gaze_y`` / ``gaze_z``, ``brightness`` / ``sharpness`` / ``area_ratio``,
            ``skin_fraction``; rows in frame order.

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


def _relative_closure(ear, interval):
    """``1 - EAR / open level`` per frame: 0 at the open-eye level, 1 at a zero EAR.

    The open-eye level is a running quantile of the face's own EAR, centred on each
    frame, so a face with narrow eyes, a turned head or a different camera gets its own
    reference. The closure is lightly smoothed with a quadratic Savitzky-Golay filter,
    which keeps the depth and the width of a dip of a few frames. A frame without an
    EAR stays ``NaN``.
    """
    window = _odd_frames(_OPEN_LEVEL_WINDOW, interval, 5)
    level = (pd.Series(ear)
             .rolling(window, center=True, min_periods=max(3, window // 4))
             .quantile(_OPEN_LEVEL_QUANTILE)
             .to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        closure = 1.0 - ear / level
    closure[~np.isfinite(closure) | ~(level > 1e-6)] = np.nan

    measured = np.isfinite(closure)
    smoothing = _odd_frames(_BLINK_SMOOTHING, interval, 5)
    if measured.sum() >= smoothing:
        index = np.arange(closure.size)
        filled = np.interp(index, index[measured], closure[measured])
        closure = np.where(measured, savgol_filter(filled, smoothing, 2), np.nan)
    return closure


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
    ``(start, end, duration, min_ear, end_index, depth)``.

    ``start`` is the time of the first frame of the dip and ``end`` the time of the
    first frame after it, as for the threshold rule. ``depth`` is the depth of the dip
    as a fraction of the open-eye level. A dip that holds a frame without an EAR, or
    whose EAR does not return on both sides, is not a blink.
    """
    if ear.size < 5 or not (np.isfinite(interval) and interval > 0):
        return []
    measured = np.isfinite(ear)
    closure = np.nan_to_num(_relative_closure(ear, interval), nan=0.0)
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
                       float(ear[first:last + 1].min()), reopening, float(depth)))
    return sorted(events)


def _blinks(frames, times, ear, settings):
    """The blink events of one EAR series with the settings of ``_blink_settings``, as
    ``(start, end, duration, min_ear, end_index, depth)``. The threshold rule does not
    measure a depth, so it is ``NaN`` there."""
    method, min_depth, threshold, min_closed_frames = settings
    if method == "adaptive":
        return _adaptive_blink_events(times, ear, _frame_interval(frames), min_depth)
    return [event + (float("nan"),)
            for event in _blink_events(times, ear, threshold, min_closed_frames)]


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
        pandas.DataFrame: One row per blink, in time order, with ``start`` and ``end``
            (s), ``duration`` (s), ``min_ear`` (the lowest EAR of the blink) and
            ``depth`` (the depth of the dip as a fraction of the open-eye level).
            ``start`` is the first frame of the blink and ``end`` the first frame after
            it. ``depth`` is ``NaN`` with ``method="threshold"``, which does not
            measure it.

    Raises:
        ValueError: If ``detection_id`` is ``None`` but a frame holds several faces, a
            frame record has no timestamp, the records are not in capture order, a
            setting is out of range, or a setting of the other method is passed.

    Example:
        ```python
        blinks = s2s.signals.detect_blinks(results, detection_id=1)
        print(len(blinks), blinks.duration.mean())

        # The fixed EAR threshold of the thesis validation, for comparison:
        reference = s2s.signals.detect_blinks(results, detection_id=1, method="threshold")
        ```
    """
    settings = _blink_settings(method, min_depth, threshold, min_closed_frames)
    frames = _frames(data)
    times, ear, _ = _track(frames, detection_id, _mean_ear)
    events = _blinks(frames, times, ear, settings)
    return pd.DataFrame([event[:4] + event[5:] for event in events],
                        columns=["start", "end", "duration", "min_ear", "depth"])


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
