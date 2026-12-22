"""Face2PPG: offline blood volume pulse extraction from a face video.

The pipeline of Alvarez Casado and Bordallo Lopez, "Face2PPG: An Unsupervised Pipeline for
Blood Volume Pulse Extraction From Faces", IEEE Journal of Biomedical and Health
Informatics 27(11), 2023, in its *Normalized* form:

1. the face is found and its landmarks are located in every frame,
2. the face is warped onto a fixed canonical face with a fixed triangle mesh
   ([`FaceNormalizer`][pysen2sem.signals.FaceNormalizer]), which removes rigid and
   non-rigid motion from the region that is measured,
3. the mean color of the normalized face gives one RGB sample per frame,
4. the RGB trace is converted to a pulse signal with an unsupervised method (OMIT, POS,
   CHROM, LGI, LAB or GREEN) and filtered to the heart rate band,
5. the heart rate is read from the spectrum of sliding windows.

The dynamic selection of facial regions of the *Multi-region* form of the paper is not
part of this module yet.

Compared with the original code, the landmarks come from the face mesh of the framework
([`FaceLandmarks`][pysen2sem.FaceLandmarks]) instead of a 68-point detector, and the
face is followed with its own mesh between detections.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from pysen2sem.signals.filters import bandpass_filter, detrend_advanced
from pysen2sem.signals.ppg.constants import (DEFAULT_RPPG_METHOD, DETREND_CUTOFF, HR_BAND,
                                             RPPG_METHODS)
from pysen2sem.signals.ppg.deep import face_oval_crop
from pysen2sem.signals.ppg.face_normalization import FaceNormalizer, face_color_means
from pysen2sem.signals.ppg.metrics import _heart_rate_series, _window_starts, bvp_to_hr

__all__ = ["Face2PPG", "Face2PPGResult", "rgb_to_bvp", "rgb_to_hr"]

# Where the method and the filters are applied, see `rgb_to_hr`.
_SCOPES = ("recording", "window")

# Methods that still run on channels without their mean level. POS, CHROM, LGI and LAB
# use the color level of the raw trace, so their channels cannot be filtered first.
_PRE_FILTERING = ("OMIT", "GREEN")


def _fill_gaps(rgb):
    """Replace missing samples (frames without a face) by the last valid sample."""
    rgb = np.array(rgb, dtype=float)
    missing = ~np.isfinite(rgb).all(axis=0)
    if not missing.any():
        return rgb
    if missing.all():
        raise ValueError("the RGB trace has no valid sample")
    index = np.where(~missing, np.arange(rgb.shape[1]), 0)
    np.maximum.accumulate(index, out=index)
    filled = rgb[:, index]
    first = int(np.argmin(missing))
    filled[:, :first] = rgb[:, [first]]
    return filled


def _smoothing_for_cutoff(cutoff, fps):
    """Smoothing parameter of the smoothness priors detrending for a cutoff in Hz.

    Away from the ends of the signal, the detrending with the smoothing parameter ``L``
    is a zero-phase high-pass with the gain ``x / (1 + x)``,
    ``x = (4 L sin(pi f / fps) ** 2) ** 2``. The gain is one half where ``x`` is one.
    """
    cutoff = float(cutoff)
    if not 0.0 < cutoff < fps / 2.0:
        raise ValueError(f"detrend_cutoff must be between 0 and fps / 2 = {fps / 2.0:g} Hz, "
                         f"got {cutoff!r}")
    return 1.0 / (4.0 * np.sin(np.pi * cutoff / fps) ** 2)


def rgb_to_bvp(rgb, fps, method=DEFAULT_RPPG_METHOD, *, filtering="post", band=HR_BAND,
               detrend_cutoff=DETREND_CUTOFF, detrend_lambda=10):
    """Convert an RGB skin trace into a filtered blood volume pulse, as in Face2PPG.

    The method is applied to the whole trace. The slow trend is removed with the
    smoothness priors detrending of Tarvainen et al., with a cutoff of 0.3 Hz, and the
    result is limited to the heart rate band with a zero-phase Butterworth filter. Frames without a face (``nan``
    samples) take the value of the last frame that had one.

    Args:
        rgb (np.ndarray): RGB skin color trace of shape ``(3, N)`` with rows R, G, B.
        fps (float): Sampling rate of the trace in Hz.
        method (str, optional): One of
            [`RPPG_METHODS`][pysen2sem.signals.ppg.constants.RPPG_METHODS]. Defaults to
            [`DEFAULT_RPPG_METHOD`][pysen2sem.signals.ppg.constants.DEFAULT_RPPG_METHOD].
        filtering (str, optional): ``"post"`` to filter the pulse returned by the method,
            ``"pre"`` to filter the three color channels before the method. ``"pre"`` is
            the order of the original Face2PPG code for OMIT. It is kept to reproduce
            that code and is accepted for OMIT and GREEN only, because POS, CHROM, LGI
            and LAB need the color level of the raw trace. Defaults to ``"post"``, which
            has the lower heart rate error for OMIT in the rPPG validation of the
            documentation (2.4 against 10.8 bpm over LGI-PPGI, PURE and UBFC-rPPG).
        band (tuple[float, float], optional): Pass band in Hz. Defaults to
            [`HR_BAND`][pysen2sem.signals.ppg.constants.HR_BAND] (0.75 to 4.0 Hz).
        detrend_cutoff (float | None, optional): Frequency in Hz at which the detrending
            halves the amplitude. The smoothing parameter is set from this frequency and
            ``fps``, so the detrending is the same for every length of trace and every
            frame rate. ``None`` selects the rule of ``detrend_lambda``. Defaults to
            [`DETREND_CUTOFF`][pysen2sem.signals.ppg.constants.DETREND_CUTOFF] (0.3 Hz).
        detrend_lambda (float, optional): Used only when ``detrend_cutoff`` is ``None``.
            The smoothing parameter of the detrending is then ``N / detrend_lambda``, as
            in [`detrend_advanced`][pysen2sem.signals.detrend_advanced], and the cutoff
            follows the length of the trace and the frame rate: the gain is one half
            near ``sqrt(detrend_lambda * fps / T) / (2 pi)`` Hz for a trace of ``T``
            seconds. With ``10`` this is 0.36 Hz for one minute at 30 Hz and 0.87 Hz
            (52 beats per minute) for 10 s at 30 Hz, where low heart rates are
            attenuated. Defaults to ``10``.

    Returns:
        np.ndarray: The pulse signal, 1-D of length ``N``.

    Raises:
        ValueError: If ``method`` or ``filtering`` is unknown, if ``"pre"`` is asked for
            a method that needs the raw trace, if ``rgb`` does not have shape ``(3, N)``,
            if it has no valid sample, if it is too short to filter, or if
            ``detrend_cutoff`` is not between 0 and ``fps / 2``.

    Example:
        ```python
        from pysen2sem.signals import rgb_to_bvp, bvp_to_hr
        bvp = rgb_to_bvp(rgb_trace, fps=30.0, method="POS")
        hr, times = bvp_to_hr(bvp, fps=30.0)
        ```
    """
    method = str(method).upper()
    if method not in RPPG_METHODS:
        raise ValueError(f"Unknown rPPG method {method!r}. Choose from {list(RPPG_METHODS)}.")
    if filtering not in ("pre", "post"):
        raise ValueError(f"filtering must be 'pre' or 'post', got {filtering!r}")
    if filtering == "pre" and method not in _PRE_FILTERING:
        raise ValueError(f"filtering='pre' removes the color level that {method} needs. "
                         f"It is available for {' and '.join(_PRE_FILTERING)} only.")
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[0] != 3:
        raise ValueError(f"expected an RGB trace of shape (3, N), got {rgb.shape}")
    rgb = _fill_gaps(rgb)
    lo, hi = float(band[0]), float(band[1])
    smoothing = None if detrend_cutoff is None else _smoothing_for_cutoff(detrend_cutoff, fps)

    def clean(signal):
        # detrend_advanced takes the smoothing parameter as N / divisor.
        divisor = detrend_lambda if smoothing is None else len(signal) / smoothing
        return bandpass_filter(detrend_advanced(signal, divisor, "Tarvainen"), lo, hi, fps)

    extractor = RPPG_METHODS[method](fps)
    if filtering == "pre":
        return np.asarray(extractor.apply(np.vstack([clean(channel) for channel in rgb])),
                          dtype=float).ravel()
    return clean(np.asarray(extractor.apply(rgb), dtype=float).ravel())


def rgb_to_hr(rgb, fps, method=DEFAULT_RPPG_METHOD, *, scope="recording", filtering="post",
              band=HR_BAND, detrend_cutoff=DETREND_CUTOFF, detrend_lambda=10, win_sec=10.0,
              step_sec=1.0, nfft=2048, selection="peak"):
    """Heart rate of each analysis window from an RGB skin trace.

    The trace becomes a pulse with [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp], and the
    heart rate of each window is read from its spectrum as in
    [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr]. ``scope`` sets where the method and the
    filters are applied:

    - ``"recording"``: once, on the whole trace. The windows are cut from the filtered
      pulse. This is the main protocol of the rPPG validation of the documentation.
    - ``"window"``: on each window on its own. The raw window is converted by the method,
      and the pulse of that window is detrended and filtered.

    With the default detrending the two scopes have the same heart rate error in the
    rPPG validation of the documentation, and the scope of the recording needs one
    conversion instead of one for each window. With ``detrend_cutoff=None`` the cutoff
    of the detrending follows the length of the signal that it receives, so a window of
    10 s is detrended more strongly than a whole recording. In recordings with a heart
    rate under 60 beats per minute a part of the windows is then read at twice the heart
    rate (see the validation page).

    Args:
        rgb (np.ndarray): RGB skin color trace of shape ``(3, N)`` with rows R, G, B.
        fps (float): Sampling rate of the trace in Hz.
        method (str, optional): One of
            [`RPPG_METHODS`][pysen2sem.signals.ppg.constants.RPPG_METHODS]. Defaults to
            [`DEFAULT_RPPG_METHOD`][pysen2sem.signals.ppg.constants.DEFAULT_RPPG_METHOD].
        scope (str, optional): ``"recording"`` or ``"window"``, see above. Defaults to
            ``"recording"``.
        filtering (str, optional): ``"post"`` or ``"pre"``, as in
            [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]. Defaults to ``"post"``.
        band (tuple[float, float], optional): Heart rate band in Hz. Defaults to
            [`HR_BAND`][pysen2sem.signals.ppg.constants.HR_BAND].
        detrend_cutoff (float | None, optional): Cutoff of the detrending in Hz, as in
            [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]. Defaults to
            [`DETREND_CUTOFF`][pysen2sem.signals.ppg.constants.DETREND_CUTOFF] (0.3 Hz).
        detrend_lambda (float, optional): Used only when ``detrend_cutoff`` is ``None``,
            as in [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]. Defaults to ``10``.
        win_sec (float, optional): Length of the windows in seconds. Defaults to ``10.0``.
        step_sec (float, optional): Step between windows in seconds. Defaults to ``1.0``.
        nfft (int, optional): FFT length of the Welch spectrum. Defaults to ``2048``.
        selection (str, optional): ``"peak"`` or ``"lobes"``, as in
            [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr]. Defaults to ``"peak"``.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(hr_bpm, times)``, the heart rate of each window
            in beats per minute and the center of each window in seconds.

    Raises:
        ValueError: If ``scope``, ``selection``, ``method`` or ``filtering`` is unknown,
            if ``rgb`` does not have shape ``(3, N)``, if it has no valid sample, if a
            window is too short to filter, or if ``detrend_cutoff`` is not between 0 and
            ``fps / 2``.

    Example:
        ```python
        from pysen2sem.signals import rgb_to_hr
        hr, times = rgb_to_hr(rgb_trace, fps=30.0, method="OMIT", scope="window")
        ```
    """
    if scope not in _SCOPES:
        raise ValueError(f"scope must be one of {_SCOPES}, got {scope!r}")
    if selection not in ("peak", "lobes"):
        raise ValueError(f"selection must be 'peak' or 'lobes', got {selection!r}")
    lo, hi = float(band[0]), float(band[1])
    options = dict(filtering=filtering, band=(lo, hi), detrend_lambda=detrend_lambda,
                   detrend_cutoff=detrend_cutoff)
    if scope == "recording":
        return bvp_to_hr(rgb_to_bvp(rgb, fps, method, **options), fps, win_sec=win_sec,
                         step_sec=step_sec, lo_hz=lo, hi_hz=hi, nfft=nfft, selection=selection)
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 2 or rgb.shape[0] != 3:
        raise ValueError(f"expected an RGB trace of shape (3, N), got {rgb.shape}")
    # Gaps are bridged on the whole trace, so that a window that starts without a face
    # takes the last sample before it.
    rgb = _fill_gaps(rgb)
    starts, width = _window_starts(rgb.shape[1], fps, win_sec, step_sec)
    pulses = ((start, rgb_to_bvp(rgb[:, start:start + width], fps, method, **options))
              for start in starts)
    return _heart_rate_series(pulses, fps, width, lo, hi, nfft, selection)


@dataclass
class Face2PPGResult:
    """Output of [`Face2PPG`][pysen2sem.signals.Face2PPG] for one video.

    Attributes:
        fps (float): Frame rate used for the analysis, in Hz.
        rgb (np.ndarray): Mean color of the normalized face, shape ``(3, N)``, rows R, G,
            B. Frames without a face are ``nan``.
        valid (np.ndarray): Boolean array of length ``N``, true where a face was found.
        bvp (np.ndarray): Filtered pulse signal of length ``N``, converted and filtered
            on the whole recording.
        hr (np.ndarray): Heart rate of each analysis window, in beats per minute.
        times (np.ndarray): Center of each analysis window, in seconds.
        method (str): The RGB to pulse method that was used.
        sides (dict): ``"left"`` and ``"right"``: mean color of each half of the face
            (sides of the person), shape ``(3, N)``.
        grid (np.ndarray | None): Mean color of each cell of the grid, shape
            ``(cells, 3, N)``, when a grid was requested.
        crops (np.ndarray | None): Crop of the face oval of each frame, RGB, shape
            ``(N, size, size, 3)``, when crops were requested. A frame without a face
            repeats the crop of the frame before it.
    """
    fps: float
    rgb: np.ndarray
    valid: np.ndarray
    bvp: np.ndarray
    hr: np.ndarray
    times: np.ndarray
    method: str
    sides: dict = field(default_factory=dict)
    grid: Optional[np.ndarray] = None
    crops: Optional[np.ndarray] = None

    @property
    def mean_hr(self) -> float:
        """Mean heart rate over the analysis windows, in beats per minute."""
        return float(np.mean(self.hr)) if len(self.hr) else float("nan")


class Face2PPG:
    """Blood volume pulse and heart rate from a face video (Face2PPG, normalized face).

    Feed the frames one by one with [`push`][pysen2sem.signals.Face2PPG.push], or give a
    whole video to [`run`][pysen2sem.signals.Face2PPG.run]. The face is detected on the
    first frame and then followed with its own mesh. The detector runs again only when
    the mesh is lost: a detection at regular intervals would disturb the measured region
    periodically and could appear as a spectral line.

    Attributes:
        method (str): The RGB to pulse method.
        normalizer (FaceNormalizer): The geometric normalization in use.
        window_sec (float): Length of the heart rate windows, in seconds.
        step_sec (float): Step between heart rate windows, in seconds.
        selection (str): How the heart rate of a window is read from its spectrum.
        scope (str): Where the method and the filters are applied for the heart rate.
        detrend_cutoff (float | None): Cutoff of the detrending in Hz. ``None`` means the
            rule of the length, see [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp].

    Example:
        ```python
        import pysen2sem as s2s
        from pysen2sem.signals import Face2PPG

        result = Face2PPG(device="cuda").run("subject.mp4")
        print(result.mean_hr, result.hr)          # beats per minute
        ```

    Note:
        Requires the ``face`` extra: ``pip install 'pysen2sem[face]'``.

    See Also:
        [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator]: the online
            estimator, which updates a heart rate while frames arrive.
        [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]: the signal part alone, for traces
            that were extracted elsewhere.
    """

    def __init__(self, method=DEFAULT_RPPG_METHOD, *, device="cpu", detector=None,
                 landmarks=None, height=240, grid=None, window_sec=10.0, step_sec=1.0,
                 selection="peak", scope="recording", detrend_cutoff=DETREND_CUTOFF,
                 crops=None, band=HR_BAND):
        """Set up the pipeline.

        Args:
            method (str, optional): One of
                [`RPPG_METHODS`][pysen2sem.signals.ppg.constants.RPPG_METHODS].
                Defaults to
                [`DEFAULT_RPPG_METHOD`][pysen2sem.signals.ppg.constants.DEFAULT_RPPG_METHOD].
            device (str | int, optional): Device of the face detector. Defaults to
                ``"cpu"``. The landmarks always run on the CPU.
            detector (callable, optional): Face detector, called with a BGR frame and
                returning a result with ``boxes`` of shape ``(N, 4)``. Defaults to
                ``None``, meaning [`Face`][pysen2sem.Face] on ``device``.
            landmarks (FaceLandmarks, optional): Landmark stage. Defaults to ``None``,
                meaning a new [`FaceLandmarks`][pysen2sem.FaceLandmarks].
            height (int, optional): Height of the normalized face in pixels. Defaults to
                ``240``.
            grid (int, optional): Also store the mean color of ``grid x grid`` cells of
                the normalized face. Defaults to ``None``.
            window_sec (float, optional): Length of the heart rate windows in seconds.
                Defaults to ``10.0``.
            step_sec (float, optional): Step between windows in seconds. Defaults to
                ``1.0``.
            selection (str, optional): How the heart rate of a window is read from its
                spectrum, as in [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr]: ``"peak"``
                for the highest peak, ``"lobes"`` for the selection among lobes with
                the previous estimates. Defaults to ``"peak"``.
            scope (str, optional): Where the method and the filters are applied for the
                heart rate, as in [`rgb_to_hr`][pysen2sem.signals.rgb_to_hr]:
                ``"recording"`` for the whole trace, ``"window"`` for each window on its
                own. The pulse signal of the result is always the one of the whole
                recording. Defaults to ``"recording"``.
            detrend_cutoff (float | None, optional): Frequency in Hz at which the
                detrending halves the amplitude, as in
                [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]. ``None`` selects a
                detrending whose cutoff follows the length of the recording. It
                attenuates low heart rates in clips shorter than about 30 s and at frame
                rates over 30 Hz. Defaults to
                [`DETREND_CUTOFF`][pysen2sem.signals.ppg.constants.DETREND_CUTOFF]
                (0.3 Hz).
            crops (int, optional): Also store a crop of the face oval of each frame,
                of ``crops x crops`` pixels, as
                [`face_oval_crop`][pysen2sem.signals.face_oval_crop] makes it. It is
                the input of a trained network such as
                [`ContrastPhys`][pysen2sem.signals.ContrastPhys]. Defaults to ``None``.
            band (tuple[float, float], optional): Heart rate band in Hz. Defaults to
                [`HR_BAND`][pysen2sem.signals.ppg.constants.HR_BAND].

        Raises:
            ValueError: If ``method``, ``selection`` or ``scope`` is unknown, or if
                ``detrend_cutoff`` is not positive.
        """
        if selection not in ("peak", "lobes"):
            raise ValueError(f"selection must be 'peak' or 'lobes', got {selection!r}")
        if scope not in _SCOPES:
            raise ValueError(f"scope must be one of {_SCOPES}, got {scope!r}")
        if detrend_cutoff is not None and not float(detrend_cutoff) > 0.0:
            raise ValueError(f"detrend_cutoff must be positive, got {detrend_cutoff!r}")
        self.selection = selection
        self.scope = scope
        self.detrend_cutoff = None if detrend_cutoff is None else float(detrend_cutoff)
        method = str(method).upper()
        if method not in RPPG_METHODS:
            raise ValueError(f"Unknown rPPG method {method!r}. Choose from {list(RPPG_METHODS)}.")
        self.method = method
        self.window_sec = float(window_sec)
        self.step_sec = float(step_sec)
        self.band = (float(band[0]), float(band[1]))
        self.grid = grid
        self.crops = int(crops) if crops else None
        self.normalizer = FaceNormalizer(height)
        if detector is None or landmarks is None:
            import pysen2sem as s2s
            detector = s2s.Face(device=device) if detector is None else detector
            landmarks = s2s.FaceLandmarks() if landmarks is None else landmarks
        self._detector = detector
        self._landmarks = landmarks
        self.reset()

    def reset(self) -> None:
        """Forget the face and the samples of the current video."""
        self._box = None
        self._samples = {"face": [], "left": [], "right": [], "grid": []}
        self._valid = []
        self._crops = []
        self.detections = 0

    def _mesh(self, frame):
        """The face mesh of the frame, following the face of the previous frame."""
        mesh = None
        if self._box is not None:
            keypoints = self._landmarks(frame, self._box[None])[0].keypoints
            mesh = None if keypoints is None else keypoints.xy
        if mesh is None:
            boxes = np.asarray(self._detector(frame).boxes, dtype=float).reshape(-1, 4)
            self.detections += 1
            if len(boxes):
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                keypoints = self._landmarks(frame, boxes[[np.argmax(areas)]])[0].keypoints
                mesh = None if keypoints is None else keypoints.xy
        if mesh is None:
            return None
        mesh = np.asarray(mesh, dtype=float)
        (x0, y0), (x1, y1) = mesh.min(axis=0), mesh.max(axis=0)
        # The landmark stage crops a square around the box. Raising the top by a fifth
        # of the height makes the box of the mesh cover the forehead like a detector box.
        self._box = np.array([x0, y0 - 0.2 * (y1 - y0), x1, y1])
        return mesh

    def push(self, frame):
        """Measure one frame.

        Args:
            frame (np.ndarray): BGR frame of shape ``(H, W, 3)``.

        Returns:
            np.ndarray | None: The mean ``(r, g, b)`` of the normalized face, or ``None``
                if no face was found in the frame.
        """
        mesh = self._mesh(frame)
        if self.crops:
            if mesh is not None:
                self._crops.append(face_oval_crop(frame, mesh, self.crops))
            else:
                self._crops.append(self._crops[-1] if self._crops
                                   else np.zeros((self.crops, self.crops, 3), np.uint8))
        if mesh is None:
            nan = np.full(3, np.nan)
            for name in ("face", "left", "right"):
                self._samples[name].append(nan)
            if self.grid:
                self._samples["grid"].append(np.full((self.grid * self.grid, 3), np.nan))
            self._valid.append(False)
            return None
        means = face_color_means(self.normalizer(frame, mesh), grid=self.grid)
        for name in ("face", "left", "right"):
            self._samples[name].append(means[name])
        if self.grid:
            self._samples["grid"].append(means["grid"])
        self._valid.append(True)
        return means["face"]

    def result(self, fps, times=None) -> Face2PPGResult:
        """Pulse signal and heart rate of the frames pushed so far.

        Args:
            fps (float): Frame rate of the video in Hz.
            times (array-like, optional): Time of each frame in seconds. When given, the
                color samples are resampled to an even ``fps`` grid first, which corrects
                dropped frames and uneven capture. Defaults to ``None``.

        Returns:
            Face2PPGResult: The measured signals.

        Raises:
            ValueError: If no frame was pushed, no face was found, or the video is too
                short to filter.
        """
        if not self._valid:
            raise ValueError("no frame was pushed")
        valid = np.array(self._valid)
        if not valid.any():
            raise ValueError("no face was found in the video")
        traces = {name: np.array(self._samples[name], dtype=float).T
                  for name in ("face", "left", "right")}
        grid = np.array(self._samples["grid"], dtype=float).transpose(1, 2, 0) if self.grid else None
        crops = np.asarray(self._crops, dtype=np.uint8) if self.crops else None
        if times is not None:
            times = np.asarray(times, dtype=float)
            even = np.arange(times[0], times[-1], 1.0 / fps)
            keep = valid.copy()

            def resample(trace):
                return np.vstack([np.interp(even, times[keep], channel[keep]) for channel in trace])

            traces = {name: resample(trace) for name, trace in traces.items()}
            if grid is not None:
                grid = np.stack([_resample_cell(cell, even, times) for cell in grid])
            valid = np.interp(even, times, valid.astype(float)) > 0.5
            if crops is not None and len(times) > 1:
                # Images are not interpolated: each sample of the grid takes the frame
                # that is nearest in time.
                after = np.clip(np.searchsorted(times, even), 1, len(times) - 1)
                crops = crops[after - ((even - times[after - 1]) < (times[after] - even))]
        bvp = rgb_to_bvp(traces["face"], fps, self.method, band=self.band,
                         detrend_cutoff=self.detrend_cutoff)
        if self.scope == "recording":
            hr, centers = bvp_to_hr(bvp, fps, win_sec=self.window_sec, step_sec=self.step_sec,
                                    lo_hz=self.band[0], hi_hz=self.band[1],
                                    selection=self.selection)
        else:
            hr, centers = rgb_to_hr(traces["face"], fps, self.method, scope=self.scope,
                                    band=self.band, detrend_cutoff=self.detrend_cutoff,
                                    win_sec=self.window_sec, step_sec=self.step_sec,
                                    selection=self.selection)
        return Face2PPGResult(fps=float(fps), rgb=traces["face"], valid=valid, bvp=bvp, hr=hr,
                              times=centers, method=self.method,
                              sides={"left": traces["left"], "right": traces["right"]}, grid=grid,
                              crops=crops)

    def run(self, source, fps=None) -> Face2PPGResult:
        """Process a whole video.

        Args:
            source (str | os.PathLike | Iterable[np.ndarray]): Path of a video file, or
                an iterable of BGR frames.
            fps (float, optional): Frame rate in Hz. Read from the file when ``source``
                is a path. Required when ``source`` is an iterable of frames.

        Returns:
            Face2PPGResult: The measured signals.

        Raises:
            ValueError: If the frame rate is unknown, the video cannot be opened, or no
                face is found.
        """
        self.reset()
        if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
            import cv2
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                raise ValueError(f"cannot open the video {source!r}")
            fps = float(capture.get(cv2.CAP_PROP_FPS)) if fps is None else float(fps)
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    self.push(frame)
            finally:
                capture.release()
        else:
            if fps is None:
                raise ValueError("give the frame rate `fps` when the source is a sequence of frames")
            for frame in source:
                self.push(frame)
        if not fps or fps <= 0:
            raise ValueError("the frame rate of the video is unknown, pass `fps`")
        return self.result(fps)


def _resample_cell(cell, even, times):
    """Resample one grid cell ``(3, N)`` to the even time grid, skipping its gaps."""
    keep = np.isfinite(cell).all(axis=0)
    if keep.sum() < 2:
        return np.full((3, len(even)), np.nan)
    return np.vstack([np.interp(even, times[keep], channel[keep]) for channel in cell])
