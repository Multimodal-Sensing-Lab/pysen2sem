"""Camera motion and camera-compensated tracked-object motion.

The estimator follows sparse background features between consecutive frames and fits
a robust partial-affine transform.  A partial affine model captures image translation,
in-plane rotation and uniform scale while avoiding the instability of a full homography
on short, ordinary video clips.

Tracked-object motion is first separated into strict image-plane components::

    observed_delta = current_center - previous_center
    camera_delta   = fitted_affine(previous_center) - previous_center
    raw_residual   = observed_delta - camera_delta

Optional stationary, aligned-parallax, and noise-floor policies create an explicitly
recorded effective camera component and final residual. The signals are useful for
removing dominant camera motion from a face or body trajectory. They are not 3-D world
displacement: detector jitter, parallax, ambiguity with aligned subject motion, and
depth changes can remain.

When focal length or horizontal field of view is supplied, image-centre translation is
also expressed as an equivalent pure-rotation yaw/pitch angle.  Those angles keep the
calibration metadata and approximation explicit; monocular translation and parallax do
not become 3-D camera pose merely by changing units from pixels to degrees.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees, hypot, log, radians, tan
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np


__all__ = [
    "CameraMotion",
    "TrackMotion",
    "CameraMotionFrame",
    "CameraMotionEstimator",
    "CameraMotionAnalyzer",
]


Point = Tuple[float, float]


def _pair(values: np.ndarray | Sequence[float]) -> Point:
    array = np.asarray(values, dtype=float).reshape(-1)
    return float(array[0]), float(array[1])


def _optional_pair(values: Optional[Point]) -> Optional[list[float]]:
    return None if values is None else [float(values[0]), float(values[1])]


@dataclass(frozen=True)
class CameraMotion:
    """Background motion from the previous frame to the current frame.

    Attributes:
        transform (np.ndarray): Effective ``2 x 3`` partial-affine matrix mapping
            coordinates in the previous frame to the current frame. It is exact
            identity when a fitted transform is classified as stationary.
        displacement_px (tuple[float, float]): Motion of the image centre in pixels.
            Positive X is right; positive Y is down.
        rotation_degrees (float): In-plane image rotation in degrees.  Because image
            Y coordinates point down, positive values appear clockwise on screen.
        scale (float): Uniform inter-frame scale.  Values above one mean the image
            expanded (camera zoom/forward motion in the simple affine model).
        tracked_features (int): Background features that passed optical-flow checks.
        inlier_features (int): Features retained by the robust affine fit.
        inlier_ratio (float): ``inlier_features / tracked_features``.
        valid (bool): Whether the estimate passed the configured reliability checks.
        status (str): Short diagnostic such as ``"ok"``, ``"stationary"``, or
            ``"initializing"``.
        yaw_degrees (float, optional): Equivalent camera yaw for this frame interval,
            positive when the camera turns right.  Available only when focal length or
            horizontal field of view was configured.  This converts image translation
            to an angle; it is not recovered 3-D pose.
        pitch_degrees (float, optional): Equivalent camera pitch, positive when the
            camera turns up.  It has the same calibration and interpretation limits as
            ``yaw_degrees``.
        roll_degrees (float, optional): Camera-roll direction opposite to the apparent
            background ``rotation_degrees``.  Available for every valid affine fit.
        angle_method (str, optional): How yaw/pitch calibration was supplied:
            ``"focal_length_px"``, ``"horizontal_fov_degrees"``, or
            ``"affine_roll_only"``.
        focal_length_px (tuple[float, float], optional): Effective ``(fx, fy)`` used for
            the equivalent-angle conversion.
        horizontal_fov_degrees (float, optional): Configured horizontal field of view,
            retained in serialized results for reproducibility.
        fitted_transform (np.ndarray, optional): Robust affine fit before the optional
            stationary gate. ``None`` when no fit was available.
        fitted_displacement_px (tuple[float, float], optional): Pre-gate image-centre
            displacement.
        fitted_rotation_degrees (float, optional): Pre-gate image rotation.
        fitted_scale (float, optional): Pre-gate affine scale.
    """

    transform: np.ndarray
    displacement_px: Point
    rotation_degrees: float
    scale: float
    tracked_features: int
    inlier_features: int
    inlier_ratio: float
    valid: bool
    status: str
    yaw_degrees: Optional[float] = None
    pitch_degrees: Optional[float] = None
    roll_degrees: Optional[float] = None
    angle_method: Optional[str] = None
    focal_length_px: Optional[Point] = None
    horizontal_fov_degrees: Optional[float] = None
    fitted_transform: Optional[np.ndarray] = None
    fitted_displacement_px: Optional[Point] = None
    fitted_rotation_degrees: Optional[float] = None
    fitted_scale: Optional[float] = None

    def __post_init__(self) -> None:
        matrix = np.asarray(self.transform, dtype=np.float64)
        if matrix.shape != (2, 3):
            raise ValueError(f"transform must have shape (2, 3), got {matrix.shape}")
        object.__setattr__(self, "transform", matrix.copy())
        if self.focal_length_px is not None:
            object.__setattr__(self, "focal_length_px", _pair(self.focal_length_px))
        if self.fitted_transform is not None:
            fitted = np.asarray(self.fitted_transform, dtype=np.float64)
            if fitted.shape != (2, 3):
                raise ValueError(
                    f"fitted_transform must have shape (2, 3), got {fitted.shape}"
                )
            object.__setattr__(self, "fitted_transform", fitted.copy())
        if self.fitted_displacement_px is not None:
            object.__setattr__(
                self,
                "fitted_displacement_px",
                _pair(self.fitted_displacement_px),
            )
        if self.fitted_rotation_degrees is not None:
            object.__setattr__(
                self,
                "fitted_rotation_degrees",
                float(self.fitted_rotation_degrees),
            )
        if self.fitted_scale is not None:
            object.__setattr__(self, "fitted_scale", float(self.fitted_scale))

    @property
    def dx(self) -> float:
        """Horizontal image-centre displacement in pixels."""
        return self.displacement_px[0]

    @property
    def dy(self) -> float:
        """Vertical image-centre displacement in pixels."""
        return self.displacement_px[1]

    def transform_point(self, point: Sequence[float]) -> Point:
        """Map one previous-frame ``(x, y)`` point into the current frame."""
        x, y = _pair(point)
        mapped = self.transform @ np.array([x, y, 1.0], dtype=np.float64)
        return float(mapped[0]), float(mapped[1])

    def fitted_transform_point(self, point: Sequence[float]) -> Point:
        """Map a point with the pre-stationary-gate affine fit.

        Custom estimators that do not supply ``fitted_transform`` fall back to the
        effective transform, preserving the original estimator protocol.
        """
        x, y = _pair(point)
        matrix = (
            self.transform
            if self.fitted_transform is None
            else self.fitted_transform
        )
        mapped = matrix @ np.array([x, y, 1.0], dtype=np.float64)
        return float(mapped[0]), float(mapped[1])

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation with explicit units."""
        return {
            "valid": bool(self.valid),
            "status": self.status,
            "dx_px": float(self.dx),
            "dy_px": float(self.dy),
            "rotation_degrees": float(self.rotation_degrees),
            "yaw_degrees": self.yaw_degrees,
            "pitch_degrees": self.pitch_degrees,
            "roll_degrees": self.roll_degrees,
            "angle_method": self.angle_method,
            "focal_length_px": _optional_pair(self.focal_length_px),
            "horizontal_fov_degrees": self.horizontal_fov_degrees,
            "scale": float(self.scale),
            "fitted_dx_px": (
                None
                if self.fitted_displacement_px is None
                else float(self.fitted_displacement_px[0])
            ),
            "fitted_dy_px": (
                None
                if self.fitted_displacement_px is None
                else float(self.fitted_displacement_px[1])
            ),
            "fitted_rotation_degrees": self.fitted_rotation_degrees,
            "fitted_scale": self.fitted_scale,
            "fitted_transform": (
                None
                if self.fitted_transform is None
                else self.fitted_transform.tolist()
            ),
            "tracked_features": int(self.tracked_features),
            "inlier_features": int(self.inlier_features),
            "inlier_ratio": float(self.inlier_ratio),
            "transform": self.transform.tolist(),
        }


@dataclass(frozen=True)
class TrackMotion:
    """Motion signals for one tracked box in one frame.

    Delta fields are ``None`` when the track was not also present in the immediately
    preceding processed frame or when camera motion was not reliable. ``camera_delta_px``
    is always the independently fitted background-affine prediction and
    ``raw_residual_delta_px`` is the strict difference from it. When optional foreground
    stationary/parallax/noise compensation is enabled, ``stationary_adjustment_px``
    records the fitted-to-identity change and ``effective_camera_delta_px`` records the
    full attributed non-subject component. ``residual_delta_px`` is the resulting final
    signal. Keeping every term makes the policy auditable instead of silently redefining
    the raw measurement. Normalized X values are fractions of frame width and normalized
    Y values are fractions of frame height.
    """

    track_id: int
    center_px: Point
    center_normalized: Point
    box_size_px: Point
    dt_seconds: Optional[float]
    observed_delta_px: Optional[Point]
    camera_delta_px: Optional[Point]
    residual_delta_px: Optional[Point]
    residual_delta_normalized: Optional[Point]
    cumulative_residual_normalized: Point
    residual_speed_px_s: Optional[float]
    residual_log_scale: Optional[float]
    residual_log_scale_per_second: Optional[float]
    raw_residual_delta_px: Optional[Point] = None
    effective_camera_delta_px: Optional[Point] = None
    stationary_adjustment_px: Optional[Point] = None
    parallax_adjustment_px: Optional[Point] = None
    noise_suppression_px: Optional[Point] = None
    compensation_method: str = "affine"

    def to_dict(self) -> dict[str, Any]:
        """Return a flat, JSON-friendly signal record."""
        return {
            "track_id": int(self.track_id),
            "center_px": list(self.center_px),
            "center_normalized": list(self.center_normalized),
            "box_size_px": list(self.box_size_px),
            "dt_seconds": self.dt_seconds,
            "observed_delta_px": _optional_pair(self.observed_delta_px),
            "camera_delta_px": _optional_pair(self.camera_delta_px),
            "raw_residual_delta_px": _optional_pair(self.raw_residual_delta_px),
            "effective_camera_delta_px": _optional_pair(
                self.effective_camera_delta_px
            ),
            "stationary_adjustment_px": _optional_pair(
                self.stationary_adjustment_px
            ),
            "parallax_adjustment_px": _optional_pair(self.parallax_adjustment_px),
            "noise_suppression_px": _optional_pair(self.noise_suppression_px),
            "compensation_method": self.compensation_method,
            "residual_delta_px": _optional_pair(self.residual_delta_px),
            "residual_delta_normalized": _optional_pair(
                self.residual_delta_normalized
            ),
            "cumulative_residual_normalized": list(
                self.cumulative_residual_normalized
            ),
            "residual_speed_px_s": self.residual_speed_px_s,
            "residual_log_scale": self.residual_log_scale,
            "residual_log_scale_per_second": self.residual_log_scale_per_second,
        }


@dataclass(frozen=True)
class CameraMotionFrame:
    """Global camera motion and per-track residuals for one processed frame."""

    frame_index: int
    timestamp: float
    frame_size: Tuple[int, int]
    camera: CameraMotion
    tracks: Tuple[TrackMotion, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly frame record."""
        width, height = self.frame_size
        return {
            "frame_index": int(self.frame_index),
            "timestamp": float(self.timestamp),
            "frame_width": int(width),
            "frame_height": int(height),
            "camera": self.camera.to_dict(),
            "tracks": [track.to_dict() for track in self.tracks],
        }


class CameraMotionEstimator:
    """Estimate inter-frame camera motion from background optical flow.

    Shi-Tomasi corners are detected outside ``exclude_boxes`` and followed with
    pyramidal Lucas-Kanade optical flow.  A forward/backward consistency check removes
    unreliable tracks, and RANSAC fits a partial-affine transform from the remaining
    background correspondences.

    Args:
        max_features (int): Maximum corners detected per frame.
        quality_level (float): Shi-Tomasi quality threshold in ``(0, 1]``.
        min_distance (float): Minimum distance between detected corners in pixels.
        exclusion_margin (float): Fractional margin added around excluded boxes.
        min_features (int): Minimum optical-flow correspondences needed for fitting.
        min_inliers (int): Minimum RANSAC inliers for a valid estimate.
        min_inlier_ratio (float): Minimum fraction of fitted points that must be inliers.
        ransac_threshold (float): RANSAC reprojection threshold in pixels.
        max_bidirectional_error (float): Maximum forward/backward flow error in pixels.
        focal_length_px (float | tuple[float, float], optional): Effective focal length
            in pixels. A scalar uses the same value for ``fx`` and ``fy``. This enables
            equivalent yaw/pitch estimates and is mutually exclusive with
            ``horizontal_fov_degrees``.
        horizontal_fov_degrees (float, optional): Horizontal field of view in degrees.
            ``fx`` is derived from the current frame width and square pixels are
            assumed (``fy = fx``). This enables equivalent yaw/pitch estimates and is
            mutually exclusive with ``focal_length_px``.
        stationary_translation_threshold_px (float): Maximum image-centre translation
            treated as zero when the rotation and scale changes also fall within their
            stationary thresholds. ``0`` disables stationary classification unless a
            different stationary threshold is positive. Defaults to ``0``.
        stationary_rotation_threshold_degrees (float): Maximum absolute image rotation
            treated as stationary. Defaults to ``0``.
        stationary_scale_threshold (float): Maximum absolute ``scale - 1`` treated as
            stationary. Defaults to ``0``.
    """

    def __init__(
        self,
        *,
        max_features: int = 500,
        quality_level: float = 0.01,
        min_distance: float = 8.0,
        exclusion_margin: float = 0.15,
        min_features: int = 12,
        min_inliers: int = 8,
        min_inlier_ratio: float = 0.35,
        ransac_threshold: float = 2.5,
        max_bidirectional_error: float = 1.5,
        focal_length_px: Optional[float | Sequence[float]] = None,
        horizontal_fov_degrees: Optional[float] = None,
        stationary_translation_threshold_px: float = 0.0,
        stationary_rotation_threshold_degrees: float = 0.0,
        stationary_scale_threshold: float = 0.0,
    ):
        if max_features < 1 or min_features < 3 or min_inliers < 3:
            raise ValueError("feature counts must be positive and fitting needs >= 3")
        if not 0.0 < quality_level <= 1.0:
            raise ValueError("quality_level must be in (0, 1]")
        if min_distance <= 0 or ransac_threshold <= 0 or max_bidirectional_error <= 0:
            raise ValueError("distance and RANSAC thresholds must be positive")
        if not 0.0 <= exclusion_margin or not 0.0 <= min_inlier_ratio <= 1.0:
            raise ValueError("margins and ratios must be non-negative and valid")
        if focal_length_px is not None and horizontal_fov_degrees is not None:
            raise ValueError(
                "focal_length_px and horizontal_fov_degrees are mutually exclusive"
            )

        focal_pair = None
        if focal_length_px is not None:
            values = np.asarray(focal_length_px, dtype=float).reshape(-1)
            if values.size == 1:
                values = np.repeat(values, 2)
            if values.size != 2 or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("focal_length_px must be one or two positive values")
            focal_pair = _pair(values)
        if horizontal_fov_degrees is not None:
            horizontal_fov_degrees = float(horizontal_fov_degrees)
            if not np.isfinite(horizontal_fov_degrees) or not (
                0.0 < horizontal_fov_degrees < 180.0
            ):
                raise ValueError("horizontal_fov_degrees must be between 0 and 180")
        stationary_thresholds = (
            stationary_translation_threshold_px,
            stationary_rotation_threshold_degrees,
            stationary_scale_threshold,
        )
        if not all(np.isfinite(value) and value >= 0 for value in stationary_thresholds):
            raise ValueError("stationary thresholds must be finite and non-negative")

        self.max_features = int(max_features)
        self.quality_level = float(quality_level)
        self.min_distance = float(min_distance)
        self.exclusion_margin = float(exclusion_margin)
        self.min_features = int(min_features)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.ransac_threshold = float(ransac_threshold)
        self.max_bidirectional_error = float(max_bidirectional_error)
        self.focal_length_px = focal_pair
        self.horizontal_fov_degrees = horizontal_fov_degrees
        self.stationary_translation_threshold_px = float(
            stationary_translation_threshold_px
        )
        self.stationary_rotation_threshold_degrees = float(
            stationary_rotation_threshold_degrees
        )
        self.stationary_scale_threshold = float(stationary_scale_threshold)
        self._stationary_thresholds_enabled = any(
            value > 0.0 for value in stationary_thresholds
        )
        self._previous_gray: Optional[np.ndarray] = None
        self._previous_boxes: list[np.ndarray] = []

    def reset(self) -> None:
        """Forget the previous frame and restart the estimator."""
        self._previous_gray = None
        self._previous_boxes = []

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame)
        if frame.ndim == 2:
            gray = frame
        elif frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("frame must be grayscale, BGR, or BGRA")
        return np.asarray(gray, dtype=np.uint8)

    @staticmethod
    def _boxes(boxes: Optional[Iterable[Sequence[float]]]) -> list[np.ndarray]:
        clean = []
        if boxes is None:
            return clean
        for box in boxes:
            values = np.asarray(box, dtype=float).reshape(-1)
            if values.size < 4 or not np.isfinite(values[:4]).all():
                continue
            x1, y1, x2, y2 = values[:4]
            if x2 > x1 and y2 > y1:
                clean.append(np.array([x1, y1, x2, y2], dtype=float))
        return clean

    def _bounds(self, box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        pad_x = (x2 - x1) * self.exclusion_margin
        pad_y = (y2 - y1) * self.exclusion_margin
        return (
            max(0, int(np.floor(x1 - pad_x))),
            max(0, int(np.floor(y1 - pad_y))),
            min(width, int(np.ceil(x2 + pad_x))),
            min(height, int(np.ceil(y2 + pad_y))),
        )

    def _mask(self, shape: tuple[int, int], boxes: list[np.ndarray]) -> np.ndarray:
        height, width = shape
        mask = np.full((height, width), 255, dtype=np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = self._bounds(box, width, height)
            mask[y1:y2, x1:x2] = 0
        return mask

    def _outside_boxes(
        self, points: np.ndarray, boxes: list[np.ndarray], shape: tuple[int, int]
    ) -> np.ndarray:
        if not boxes:
            return np.ones(len(points), dtype=bool)
        height, width = shape
        outside = np.ones(len(points), dtype=bool)
        xs, ys = points[:, 0], points[:, 1]
        for box in boxes:
            x1, y1, x2, y2 = self._bounds(box, width, height)
            outside &= ~((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2))
        return outside

    @staticmethod
    def _identity(
        status: str,
        *,
        tracked_features: int = 0,
        inlier_features: int = 0,
        inlier_ratio: float = 0.0,
    ) -> CameraMotion:
        return CameraMotion(
            transform=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            displacement_px=(0.0, 0.0),
            rotation_degrees=0.0,
            scale=1.0,
            tracked_features=tracked_features,
            inlier_features=inlier_features,
            inlier_ratio=inlier_ratio,
            valid=False,
            status=status,
        )

    def _finish(
        self, gray: np.ndarray, boxes: list[np.ndarray], motion: CameraMotion
    ) -> CameraMotion:
        self._previous_gray = gray
        self._previous_boxes = boxes
        return motion

    def _angle_signals(
        self,
        displacement: Sequence[float],
        image_rotation_degrees: float,
        frame_width: int,
    ) -> tuple[Optional[float], Optional[float], float, str, Optional[Point]]:
        """Convert affine image motion to explicitly approximate camera angles.

        Translation in a 2-D image cannot distinguish camera rotation from physical
        translation and parallax.  With intrinsics, however, its centre displacement
        can be expressed as the *equivalent* pure-rotation angle.  Keeping this
        conversion next to the estimator makes its sign convention and calibration
        metadata consistent in plots, JSON and CSV exports.
        """
        roll = -float(image_rotation_degrees)
        focal = self.focal_length_px
        method = "focal_length_px"
        if focal is None and self.horizontal_fov_degrees is not None:
            fx = (frame_width / 2.0) / tan(radians(self.horizontal_fov_degrees) / 2.0)
            focal = (fx, fx)  # square pixels; no vertical FOV was supplied
            method = "horizontal_fov_degrees"
        if focal is None:
            return None, None, roll, "affine_roll_only", None

        dx, dy = _pair(displacement)
        fx, fy = focal
        # Background moving left corresponds to the camera turning right. Background
        # moving down corresponds to the camera turning up. These are equivalent
        # rotations only; physical translation and parallax can produce the same flow.
        yaw = -degrees(atan2(dx, fx))
        pitch = degrees(atan2(dy, fy))
        return yaw, pitch, roll, method, focal

    def update(
        self,
        frame: np.ndarray,
        exclude_boxes: Optional[Iterable[Sequence[float]]] = None,
    ) -> CameraMotion:
        """Estimate motion from the previous frame to ``frame``.

        Args:
            frame (np.ndarray): Current grayscale, BGR, or BGRA frame.
            exclude_boxes (iterable, optional): Moving-object boxes in the current
                frame.  These areas and the preceding frame's boxes are omitted so
                faces/people do not define the camera model.

        Returns:
            CameraMotion: The robust inter-frame transform.  The first call and failed
                estimates return an identity transform with ``valid=False``.
        """
        gray = self._gray(frame)
        boxes = self._boxes(exclude_boxes)
        previous_gray = self._previous_gray
        if previous_gray is None:
            return self._finish(gray, boxes, self._identity("initializing"))
        if previous_gray.shape != gray.shape:
            return self._finish(gray, boxes, self._identity("frame_size_changed"))

        feature_mask = self._mask(previous_gray.shape, self._previous_boxes)
        previous_points = cv2.goodFeaturesToTrack(
            previous_gray,
            mask=feature_mask,
            maxCorners=self.max_features,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=7,
        )
        if previous_points is None or previous_points.shape[0] < self.min_features:
            count = 0 if previous_points is None else int(previous_points.shape[0])
            return self._finish(
                gray, boxes, self._identity("not_enough_features", tracked_features=count)
            )
        previous_points = np.asarray(previous_points, dtype=np.float32)

        # OpenCV's generated type stubs do not accept ``None`` for nextPts even
        # though the documented Python API does; runtime allocates the array here.
        # noinspection PyTypeChecker
        current, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if current is None or forward_status is None:
            return self._finish(gray, boxes, self._identity("optical_flow_failed"))

        # noinspection PyTypeChecker
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            previous_gray,
            current,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if backward is None or backward_status is None:
            return self._finish(gray, boxes, self._identity("backward_flow_failed"))

        previous_2d = previous_points.reshape(-1, 2)
        current_2d = current.reshape(-1, 2)
        backward_2d = backward.reshape(-1, 2)
        flow_ok = forward_status.reshape(-1).astype(bool)
        flow_ok &= backward_status.reshape(-1).astype(bool)
        flow_ok &= np.isfinite(current_2d).all(axis=1)
        flow_ok &= np.linalg.norm(previous_2d - backward_2d, axis=1) <= (
            self.max_bidirectional_error
        )
        flow_ok &= self._outside_boxes(current_2d, boxes, gray.shape)

        source = previous_2d[flow_ok]
        target = current_2d[flow_ok]
        tracked_count = len(source)
        if tracked_count < self.min_features:
            return self._finish(
                gray,
                boxes,
                self._identity("not_enough_consistent_features", tracked_features=tracked_count),
            )

        matrix, inliers = cv2.estimateAffinePartial2D(
            source,
            target,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_threshold,
            maxIters=2000,
            confidence=0.99,
            refineIters=10,
        )
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return self._finish(
                gray,
                boxes,
                self._identity("affine_fit_failed", tracked_features=tracked_count),
            )

        inlier_count = int(np.count_nonzero(inliers))
        inlier_ratio = inlier_count / tracked_count
        scale = hypot(float(matrix[0, 0]), float(matrix[1, 0]))
        reliable = (
            inlier_count >= self.min_inliers
            and inlier_ratio >= self.min_inlier_ratio
            and np.isfinite(scale)
            and scale > 0.0
        )
        if not reliable:
            return self._finish(
                gray,
                boxes,
                self._identity(
                    "unreliable_affine_fit",
                    tracked_features=tracked_count,
                    inlier_features=inlier_count,
                    inlier_ratio=inlier_ratio,
                ),
            )

        centre = np.array(
            [gray.shape[1] / 2.0, gray.shape[0] / 2.0, 1.0], dtype=float
        )
        mapped_centre = matrix @ centre
        displacement = mapped_centre - centre[:2]
        image_rotation = degrees(
            atan2(float(matrix[1, 0]), float(matrix[0, 0]))
        )
        fitted_matrix = np.asarray(matrix, dtype=np.float64).copy()
        fitted_displacement = _pair(displacement)
        fitted_rotation = float(image_rotation)
        fitted_scale = float(scale)
        status = "ok"
        if (
            self._stationary_thresholds_enabled
            and hypot(*displacement)
            <= self.stationary_translation_threshold_px
            and abs(image_rotation)
            <= self.stationary_rotation_threshold_degrees
            and abs(scale - 1.0) <= self.stationary_scale_threshold
        ):
            # A robust fit can still report coherent sub-pixel drift from compression,
            # generated-video shimmer, or optical-flow quantization. Preserve the fit
            # quality fields, but return an exact identity so "stationary" does not
            # integrate into a fictitious camera trajectory.
            matrix = np.array(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
            )
            displacement = np.zeros(2, dtype=np.float64)
            image_rotation = 0.0
            scale = 1.0
            status = "stationary"
        yaw, pitch, roll, angle_method, focal = self._angle_signals(
            displacement, image_rotation, gray.shape[1]
        )
        motion = CameraMotion(
            transform=matrix,
            displacement_px=_pair(displacement),
            rotation_degrees=image_rotation,
            scale=scale,
            tracked_features=tracked_count,
            inlier_features=inlier_count,
            inlier_ratio=inlier_ratio,
            valid=True,
            status=status,
            yaw_degrees=yaw,
            pitch_degrees=pitch,
            roll_degrees=roll,
            angle_method=angle_method,
            focal_length_px=focal,
            horizontal_fov_degrees=self.horizontal_fov_degrees,
            fitted_transform=fitted_matrix,
            fitted_displacement_px=fitted_displacement,
            fitted_rotation_degrees=fitted_rotation,
            fitted_scale=fitted_scale,
        )
        return self._finish(gray, boxes, motion)


@dataclass
class _TrackState:
    center: Point
    area: float
    sequence_index: int
    timestamp: float
    cumulative_residual_px: Point


class _MotionEstimator(Protocol):
    """Structural type used to make custom/test estimators injectable."""

    def reset(self) -> None:
        ...

    def update(
        self,
        frame: np.ndarray,
        exclude_boxes: Optional[Iterable[Sequence[float]]] = None,
    ) -> CameraMotion:
        ...


class CameraMotionAnalyzer:
    """Combine global camera estimation with per-track residual trajectories.

    ``tracks`` may contain PySen2Sem ``Instance`` objects or mappings with ``id`` and
    ``box`` fields.  A track must occur on consecutive calls before a delta is emitted;
    after an occlusion/re-entry it starts a new segment instead of joining two points
    across an unknown interval.

    The optional foreground-parallax heuristic handles a common moving-camera failure:
    a nearby static face translates more than a distant background because of depth.
    During strong, translation-dominant camera motion, only the portion of the raw
    residual aligned with the independently estimated background motion is attributed
    to parallax. It is intentionally opt-in because simultaneous real subject motion in
    exactly that direction is monocularly ambiguous and may also be removed. Raw affine
    residuals and every adjustment remain available in :class:`TrackMotion`.

    Args:
        estimator (_MotionEstimator, optional): Background-motion estimator.
        foreground_parallax_compensation (bool): Enable the aligned foreground-motion
            heuristic described above. Defaults to ``False``.
        parallax_min_camera_motion_px (float): Minimum predicted camera displacement at
            the track before the heuristic can activate. Defaults to ``2`` pixels.
        parallax_min_alignment (float): Minimum cosine similarity between observed and
            predicted camera motion. Defaults to ``0.85``.
        parallax_ratio_range (tuple[float, float]): Plausible observed/camera magnitude
            ratio. Defaults to ``(0.3, 3.0)``.
        parallax_max_rotation_degrees (float): Disable the heuristic above this absolute
            background image rotation. Defaults to ``0.15`` degrees/frame.
        parallax_max_scale_change (float): Disable it when ``abs(scale - 1)`` exceeds
            this value. Defaults to ``0.01``.
        residual_deadband_px (float): Residual magnitudes at or below this detector/noise
            floor are set to zero. Defaults to ``0`` (disabled).
    """

    def __init__(
        self,
        estimator: Optional[_MotionEstimator] = None,
        *,
        foreground_parallax_compensation: bool = False,
        parallax_min_camera_motion_px: float = 2.0,
        parallax_min_alignment: float = 0.85,
        parallax_ratio_range: tuple[float, float] = (0.3, 3.0),
        parallax_max_rotation_degrees: float = 0.15,
        parallax_max_scale_change: float = 0.01,
        residual_deadband_px: float = 0.0,
    ):
        ratio_min, ratio_max = (float(value) for value in parallax_ratio_range)
        thresholds = (
            parallax_min_camera_motion_px,
            parallax_max_rotation_degrees,
            parallax_max_scale_change,
            residual_deadband_px,
        )
        if not all(np.isfinite(value) and value >= 0 for value in thresholds):
            raise ValueError("parallax and residual thresholds must be non-negative")
        if not 0.0 <= parallax_min_alignment <= 1.0:
            raise ValueError("parallax_min_alignment must be between 0 and 1")
        if not 0.0 < ratio_min <= ratio_max:
            raise ValueError("parallax_ratio_range must contain positive ordered values")

        self.estimator = estimator if estimator is not None else CameraMotionEstimator()
        self.foreground_parallax_compensation = bool(
            foreground_parallax_compensation
        )
        self.parallax_min_camera_motion_px = float(parallax_min_camera_motion_px)
        self.parallax_min_alignment = float(parallax_min_alignment)
        self.parallax_ratio_range = (ratio_min, ratio_max)
        self.parallax_max_rotation_degrees = float(parallax_max_rotation_degrees)
        self.parallax_max_scale_change = float(parallax_max_scale_change)
        self.residual_deadband_px = float(residual_deadband_px)
        self._states: dict[int, _TrackState] = {}
        self._sequence_index = 0

    def reset(self) -> None:
        """Clear the camera and tracked-object history."""
        self.estimator.reset()
        self._states.clear()
        self._sequence_index = 0

    @staticmethod
    def _track(track: object) -> Optional[tuple[int, np.ndarray]]:
        if isinstance(track, Mapping):
            track_id, box = track.get("id"), track.get("box")
        else:
            track_id, box = getattr(track, "id", None), getattr(track, "box", None)
        if not isinstance(track_id, (int, np.integer)) or box is None:
            return None
        normalized_id = int(track_id)
        values = np.asarray(box, dtype=float).reshape(-1)
        if values.size < 4 or not np.isfinite(values[:4]).all():
            return None
        x1, y1, x2, y2 = values[:4]
        if x2 <= x1 or y2 <= y1:
            return None
        return normalized_id, np.array([x1, y1, x2, y2], dtype=float)

    def _compensate_track_delta(
        self,
        observed: Point,
        camera_delta: Point,
        stationary_camera_delta: Point,
        motion: CameraMotion,
    ) -> tuple[Point, Point, Point, Point, Point, Point, str]:
        """Return raw/auditable and optional heuristic compensation components."""
        observed_array = np.asarray(observed, dtype=float)
        camera_array = np.asarray(camera_delta, dtype=float)
        stationary_camera_array = np.asarray(stationary_camera_delta, dtype=float)
        raw_residual = observed_array - camera_array
        effective_camera = stationary_camera_array.copy()
        stationary_adjustment = stationary_camera_array - camera_array
        parallax_adjustment = np.zeros(2, dtype=float)
        noise_suppression = np.zeros(2, dtype=float)
        methods = ["affine"]
        if motion.status == "stationary":
            methods.append("stationary")

        camera_magnitude = float(np.linalg.norm(stationary_camera_array))
        observed_magnitude = float(np.linalg.norm(observed_array))
        if (
            self.foreground_parallax_compensation
            and camera_magnitude >= self.parallax_min_camera_motion_px
            and observed_magnitude > 0.0
            and abs(motion.rotation_degrees)
            <= self.parallax_max_rotation_degrees
            and abs(motion.scale - 1.0) <= self.parallax_max_scale_change
        ):
            alignment = float(
                np.dot(observed_array, stationary_camera_array)
                / (observed_magnitude * camera_magnitude)
            )
            magnitude_ratio = observed_magnitude / camera_magnitude
            ratio_min, ratio_max = self.parallax_ratio_range
            if (
                alignment >= self.parallax_min_alignment
                and ratio_min <= magnitude_ratio <= ratio_max
            ):
                camera_direction = stationary_camera_array / camera_magnitude
                parallax_adjustment = (
                    float(np.dot(raw_residual, camera_direction)) * camera_direction
                )
                effective_camera += parallax_adjustment
                methods.append("aligned_parallax")

        residual = observed_array - effective_camera
        if (
            self.residual_deadband_px > 0.0
            and float(np.linalg.norm(residual)) <= self.residual_deadband_px
        ):
            noise_suppression = residual.copy()
            effective_camera += noise_suppression
            residual = np.zeros(2, dtype=float)
            methods.append("deadband")

        return (
            _pair(raw_residual),
            _pair(effective_camera),
            _pair(stationary_adjustment),
            _pair(parallax_adjustment),
            _pair(noise_suppression),
            _pair(residual),
            "+".join(methods),
        )

    def update(
        self,
        frame: np.ndarray,
        tracks: Sequence[object],
        *,
        timestamp: Optional[float] = None,
        frame_index: Optional[int] = None,
        exclude_boxes: Optional[Iterable[Sequence[float]]] = None,
    ) -> CameraMotionFrame:
        """Analyze one frame and its tracked boxes.

        Args:
            frame (np.ndarray): Clean current video frame.
            tracks (sequence): Objects or mappings carrying ``id`` and ``box``.
            timestamp (float, optional): Seconds from the start of the video.
            frame_index (int, optional): Source frame index.
            exclude_boxes (iterable, optional): All detected moving-object boxes to
                exclude from the camera fit.  Defaults to the tracked boxes.

        Returns:
            CameraMotionFrame: Global and per-track signals for this frame.
        """
        height, width = np.asarray(frame).shape[:2]
        if width < 1 or height < 1:
            raise ValueError("frame must have non-zero width and height")

        parsed: list[tuple[int, np.ndarray]] = []
        for track in tracks:
            item = self._track(track)
            if item is not None:
                parsed.append(item)
        tracked_boxes = [box for _, box in parsed]
        motion = self.estimator.update(
            frame, tracked_boxes if exclude_boxes is None else exclude_boxes
        )

        sequence_index = self._sequence_index
        current_time = float(sequence_index if timestamp is None else timestamp)
        current_frame = sequence_index if frame_index is None else int(frame_index)
        track_motion = []

        for track_id, box in parsed:
            x1, y1, x2, y2 = box
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            size = (x2 - x1, y2 - y1)
            area = size[0] * size[1]
            previous = self._states.get(track_id)

            dt = None
            observed = camera_delta = residual = residual_normalized = None
            raw_residual = effective_camera = stationary_adjustment = None
            parallax_adjustment = None
            noise_suppression = None
            compensation_method = "affine"
            residual_speed = residual_log_scale = residual_scale_rate = None
            cumulative_px = (0.0, 0.0)
            if (previous is not None
                    and previous.sequence_index == sequence_index - 1
                    and current_time > previous.timestamp):
                dt = current_time - previous.timestamp
                cumulative_px = previous.cumulative_residual_px
                if motion.valid:
                    fitted_prediction = motion.fitted_transform_point(previous.center)
                    stationary_prediction = motion.transform_point(previous.center)
                    observed = (
                        center[0] - previous.center[0],
                        center[1] - previous.center[1],
                    )
                    camera_delta = (
                        fitted_prediction[0] - previous.center[0],
                        fitted_prediction[1] - previous.center[1],
                    )
                    stationary_camera_delta = (
                        stationary_prediction[0] - previous.center[0],
                        stationary_prediction[1] - previous.center[1],
                    )
                    (
                        raw_residual,
                        effective_camera,
                        stationary_adjustment,
                        parallax_adjustment,
                        noise_suppression,
                        residual,
                        compensation_method,
                    ) = self._compensate_track_delta(
                        observed, camera_delta, stationary_camera_delta, motion
                    )
                    residual_normalized = (residual[0] / width, residual[1] / height)
                    cumulative_px = (
                        cumulative_px[0] + residual[0],
                        cumulative_px[1] + residual[1],
                    )
                    residual_speed = hypot(*residual) / dt
                    if previous.area > 0.0 and area > 0.0 and motion.scale > 0.0:
                        observed_log_scale = 0.5 * log(area / previous.area)
                        residual_log_scale = observed_log_scale - log(motion.scale)
                        residual_scale_rate = residual_log_scale / dt

            cumulative_normalized = (
                cumulative_px[0] / width,
                cumulative_px[1] / height,
            )
            track_motion.append(
                TrackMotion(
                    track_id=track_id,
                    center_px=center,
                    center_normalized=(center[0] / width, center[1] / height),
                    box_size_px=size,
                    dt_seconds=dt,
                    observed_delta_px=observed,
                    camera_delta_px=camera_delta,
                    residual_delta_px=residual,
                    residual_delta_normalized=residual_normalized,
                    cumulative_residual_normalized=cumulative_normalized,
                    residual_speed_px_s=residual_speed,
                    residual_log_scale=residual_log_scale,
                    residual_log_scale_per_second=residual_scale_rate,
                    raw_residual_delta_px=raw_residual,
                    effective_camera_delta_px=effective_camera,
                    stationary_adjustment_px=stationary_adjustment,
                    parallax_adjustment_px=parallax_adjustment,
                    noise_suppression_px=noise_suppression,
                    compensation_method=compensation_method,
                )
            )
            self._states[track_id] = _TrackState(
                center=center,
                area=area,
                sequence_index=sequence_index,
                timestamp=current_time,
                cumulative_residual_px=cumulative_px,
            )

        # Bound state growth on long streams while retaining enough information to
        # recognize that a reappearing track has a gap and must be re-baselined.
        stale_before = sequence_index - 300
        self._states = {
            track_id: state
            for track_id, state in self._states.items()
            if state.sequence_index >= stale_before
        }
        self._sequence_index += 1

        return CameraMotionFrame(
            frame_index=current_frame,
            timestamp=current_time,
            frame_size=(width, height),
            camera=motion,
            tracks=tuple(track_motion),
        )
