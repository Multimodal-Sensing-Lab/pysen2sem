"""Background camera motion and camera-compensated tracked-box signals."""

import importlib.util
import json
from math import atan2, degrees, hypot
from pathlib import Path

import cv2
import numpy as np
import pytest

import pysen2sem as s2s
from pysen2sem.signals import (
    CameraMotion,
    CameraMotionAnalyzer,
    CameraMotionEstimator,
    CameraMotionFrame,
    CameraMotionPlotter,
    TrackMotion,
    TrackedMotionPlotter,
)


def _motion(matrix, *, valid=True, status="ok", **angle_signals):
    matrix = np.asarray(matrix, dtype=float)
    centre = np.array([50.0, 50.0, 1.0])
    delta = matrix @ centre - centre[:2]
    return CameraMotion(
        transform=matrix,
        displacement_px=(float(delta[0]), float(delta[1])),
        rotation_degrees=degrees(atan2(matrix[1, 0], matrix[0, 0])),
        scale=hypot(matrix[0, 0], matrix[1, 0]),
        tracked_features=50,
        inlier_features=45,
        inlier_ratio=0.9,
        valid=valid,
        status=status,
        **angle_signals,
    )


class _Estimator:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.index = 0

    def reset(self):
        self.index = 0

    def update(self, frame, exclude_boxes=None):
        _ = frame, exclude_boxes
        output = self.outputs[self.index]
        self.index += 1
        return output


def test_sparse_background_flow_recovers_image_translation():
    rng = np.random.default_rng(4)
    first = rng.integers(0, 256, size=(180, 240), dtype=np.uint8)
    first = cv2.GaussianBlur(first, (3, 3), 0)
    matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]], dtype=np.float32)
    second = cv2.warpAffine(first, matrix, (240, 180), borderMode=cv2.BORDER_REFLECT)

    estimator = CameraMotionEstimator()
    initial = estimator.update(first, exclude_boxes=np.empty((0, 4)))
    estimated = estimator.update(second, exclude_boxes=np.empty((0, 4)))

    assert not initial.valid and initial.status == "initializing"
    assert estimated.valid
    assert estimated.dx == pytest.approx(6.0, abs=0.35)
    assert estimated.dy == pytest.approx(-4.0, abs=0.35)
    assert estimated.scale == pytest.approx(1.0, abs=0.01)
    assert estimated.inlier_features >= 8


def test_reliable_subpixel_background_drift_can_be_classified_as_stationary():
    rng = np.random.default_rng(12)
    first = rng.integers(0, 256, size=(180, 240), dtype=np.uint8)
    first = cv2.GaussianBlur(first, (3, 3), 0)
    drift = np.array([[1.0, 0.0, 0.4], [0.0, 1.0, -0.25]], dtype=np.float32)
    second = cv2.warpAffine(first, drift, (240, 180), borderMode=cv2.BORDER_REFLECT)
    estimator = CameraMotionEstimator(
        stationary_translation_threshold_px=1.0,
        stationary_rotation_threshold_degrees=0.05,
        stationary_scale_threshold=0.001,
    )

    estimator.update(first)
    estimated = estimator.update(second)

    assert estimated.valid
    assert estimated.status == "stationary"
    assert estimated.displacement_px == (0.0, 0.0)
    assert estimated.rotation_degrees == 0.0
    assert estimated.scale == 1.0
    np.testing.assert_allclose(estimated.transform, [[1, 0, 0], [0, 1, 0]])
    assert estimated.fitted_displacement_px == pytest.approx((0.4, -0.25), abs=0.1)
    assert estimated.fitted_rotation_degrees == pytest.approx(0.0, abs=0.05)
    assert estimated.fitted_scale == pytest.approx(1.0, abs=0.001)
    assert estimated.fitted_transform is not None
    assert estimated.tracked_features > 0
    assert estimated.inlier_features > 0
    json.dumps(estimated.to_dict())


def test_field_of_view_produces_explicit_equivalent_camera_angles():
    rng = np.random.default_rng(7)
    first = rng.integers(0, 256, size=(180, 240), dtype=np.uint8)
    first = cv2.GaussianBlur(first, (3, 3), 0)
    matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, -4.0]], dtype=np.float32)
    second = cv2.warpAffine(first, matrix, (240, 180), borderMode=cv2.BORDER_REFLECT)
    estimator = CameraMotionEstimator(horizontal_fov_degrees=90.0)

    estimator.update(first)
    estimated = estimator.update(second)

    # At 90° horizontal FOV, fx = width / 2 = 120 px. Background movement has
    # the opposite horizontal sign to equivalent camera yaw.
    assert estimated.valid
    assert estimated.focal_length_px == pytest.approx((120.0, 120.0))
    assert estimated.yaw_degrees == pytest.approx(-degrees(atan2(6.0, 120.0)), abs=0.2)
    assert estimated.pitch_degrees == pytest.approx(degrees(atan2(-4.0, 120.0)), abs=0.2)
    assert estimated.roll_degrees == pytest.approx(-estimated.rotation_degrees)
    assert estimated.angle_method == "horizontal_fov_degrees"
    assert estimated.to_dict()["horizontal_fov_degrees"] == 90.0


def test_camera_angle_calibration_is_validated_and_never_silently_combined():
    with pytest.raises(ValueError, match="mutually exclusive"):
        CameraMotionEstimator(focal_length_px=800, horizontal_fov_degrees=60)
    with pytest.raises(ValueError, match="between 0 and 180"):
        CameraMotionEstimator(horizontal_fov_degrees=180)
    with pytest.raises(ValueError, match="positive"):
        CameraMotionEstimator(focal_length_px=(800, 0))
    with pytest.raises(ValueError, match="stationary thresholds"):
        CameraMotionEstimator(stationary_translation_threshold_px=-0.1)


def test_analyzer_separates_camera_and_track_motion():
    identity = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    camera_shift = _motion([[1, 0, 5], [0, 1, 2]])
    analyzer = CameraMotionAnalyzer(_Estimator([identity, camera_shift]))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(
        frame,
        [{"id": 7, "box": [10, 10, 30, 30]}],
        timestamp=0.0,
        frame_index=0,
    )
    result = analyzer.update(
        frame,
        [{"id": 7, "box": [18, 13, 38, 33]}],
        timestamp=0.1,
        frame_index=1,
    )
    track = result.tracks[0]

    assert track.observed_delta_px == pytest.approx((8.0, 3.0))
    assert track.camera_delta_px == pytest.approx((5.0, 2.0))
    assert track.raw_residual_delta_px == pytest.approx((3.0, 1.0))
    assert track.effective_camera_delta_px == pytest.approx((5.0, 2.0))
    assert track.residual_delta_px == pytest.approx((3.0, 1.0))
    assert track.compensation_method == "affine"
    assert track.residual_delta_normalized == pytest.approx((0.03, 0.01))
    assert track.cumulative_residual_normalized == pytest.approx((0.03, 0.01))
    assert track.residual_speed_px_s == pytest.approx(np.sqrt(10.0) / 0.1)
    assert track.residual_log_scale == pytest.approx(0.0)
    json.dumps(result.to_dict())


def test_aligned_foreground_parallax_is_separate_and_auditable():
    initial = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    camera_shift = _motion([[1, 0, 10], [0, 1, 0]])
    analyzer = CameraMotionAnalyzer(
        _Estimator([initial, camera_shift]),
        foreground_parallax_compensation=True,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(frame, [{"id": 1, "box": [10, 10, 30, 30]}], timestamp=0.0)
    track = analyzer.update(
        frame,
        [{"id": 1, "box": [24, 11, 44, 31]}],
        timestamp=0.1,
    ).tracks[0]

    assert track.observed_delta_px == pytest.approx((14.0, 1.0))
    assert track.camera_delta_px == pytest.approx((10.0, 0.0))
    assert track.raw_residual_delta_px == pytest.approx((4.0, 1.0))
    assert track.parallax_adjustment_px == pytest.approx((4.0, 0.0))
    assert track.effective_camera_delta_px == pytest.approx((14.0, 0.0))
    assert track.residual_delta_px == pytest.approx((0.0, 1.0))
    assert track.compensation_method == "affine+aligned_parallax"


def test_parallax_gate_preserves_motion_when_background_is_stationary():
    initial = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    stationary = _motion([[1, 0, 0], [0, 1, 0]], status="stationary")
    analyzer = CameraMotionAnalyzer(
        _Estimator([initial, stationary]),
        foreground_parallax_compensation=True,
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(frame, [{"id": 1, "box": [10, 10, 30, 30]}], timestamp=0.0)
    track = analyzer.update(
        frame,
        [{"id": 1, "box": [14, 13, 34, 33]}],
        timestamp=0.1,
    ).tracks[0]

    assert track.raw_residual_delta_px == pytest.approx((4.0, 3.0))
    assert track.stationary_adjustment_px == (0.0, 0.0)
    assert track.parallax_adjustment_px == (0.0, 0.0)
    assert track.residual_delta_px == pytest.approx((4.0, 3.0))
    assert track.compensation_method == "affine+stationary"


def test_stationary_adjustment_keeps_pre_gate_affine_fit_auditable():
    initial = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    fitted = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.25]])
    stationary = CameraMotion(
        transform=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        displacement_px=(0.0, 0.0),
        rotation_degrees=0.0,
        scale=1.0,
        tracked_features=50,
        inlier_features=45,
        inlier_ratio=0.9,
        valid=True,
        status="stationary",
        fitted_transform=fitted,
        fitted_displacement_px=(0.5, -0.25),
        fitted_rotation_degrees=0.0,
        fitted_scale=1.0,
    )
    analyzer = CameraMotionAnalyzer(_Estimator([initial, stationary]))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(frame, [{"id": 1, "box": [10, 10, 30, 30]}], timestamp=0.0)
    track = analyzer.update(
        frame,
        [{"id": 1, "box": [14, 13, 34, 33]}],
        timestamp=0.1,
    ).tracks[0]

    assert track.camera_delta_px == pytest.approx((0.5, -0.25))
    assert track.raw_residual_delta_px == pytest.approx((3.5, 3.25))
    assert track.stationary_adjustment_px == pytest.approx((-0.5, 0.25))
    assert track.effective_camera_delta_px == (0.0, 0.0)
    assert track.residual_delta_px == pytest.approx((4.0, 3.0))
    assert track.compensation_method == "affine+stationary"


def test_residual_deadband_retains_raw_detector_jitter():
    initial = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    stationary = _motion([[1, 0, 0], [0, 1, 0]], status="stationary")
    analyzer = CameraMotionAnalyzer(
        _Estimator([initial, stationary]), residual_deadband_px=0.75
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(frame, [{"id": 1, "box": [10, 10, 30, 30]}], timestamp=0.0)
    track = analyzer.update(
        frame,
        [{"id": 1, "box": [10.3, 10.4, 30.3, 30.4]}],
        timestamp=0.1,
    ).tracks[0]

    assert track.raw_residual_delta_px == pytest.approx((0.3, 0.4))
    assert track.noise_suppression_px == pytest.approx((0.3, 0.4))
    assert track.effective_camera_delta_px == pytest.approx((0.3, 0.4))
    assert track.residual_delta_px == (0.0, 0.0)
    assert track.compensation_method == "affine+stationary+deadband"


def test_parallax_and_residual_thresholds_are_validated():
    with pytest.raises(ValueError, match="non-negative"):
        CameraMotionAnalyzer(residual_deadband_px=-1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        CameraMotionAnalyzer(parallax_min_alignment=1.1)
    with pytest.raises(ValueError, match="positive ordered"):
        CameraMotionAnalyzer(parallax_ratio_range=(2.0, 1.0))


def test_track_reappearance_starts_a_new_motion_segment():
    identity = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    shift = _motion([[1, 0, 1], [0, 1, 0]])
    analyzer = CameraMotionAnalyzer(_Estimator([identity, shift, shift]))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    analyzer.update(frame, [{"id": 1, "box": [0, 0, 10, 10]}], timestamp=0.0)
    analyzer.update(frame, [], timestamp=0.1)
    returned = analyzer.update(
        frame, [{"id": 1, "box": [20, 0, 30, 10]}], timestamp=0.2
    ).tracks[0]

    assert returned.observed_delta_px is None
    assert returned.residual_delta_px is None
    assert returned.cumulative_residual_normalized == (0.0, 0.0)


def test_analyzer_compensates_rotation_and_zoom_at_each_track_location():
    angle = np.deg2rad(4.0)
    scale = 1.03
    matrix = np.array([
        [scale * np.cos(angle), -scale * np.sin(angle), 2.0],
        [scale * np.sin(angle), scale * np.cos(angle), -1.0],
    ])
    initial = _motion([[1, 0, 0], [0, 1, 0]], valid=False, status="initializing")
    analyzer = CameraMotionAnalyzer(_Estimator([initial, _motion(matrix)]))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    previous_center = np.array([60.0, 40.0, 1.0])
    current_center = matrix @ previous_center + np.array([2.5, -1.5])

    analyzer.update(frame, [{"id": 2, "box": [55, 35, 65, 45]}], timestamp=0.0)
    track = analyzer.update(
        frame,
        [{
            "id": 2,
            "box": [
                current_center[0] - 5.0 * scale,
                current_center[1] - 5.0 * scale,
                current_center[0] + 5.0 * scale,
                current_center[1] + 5.0 * scale,
            ],
        }],
        timestamp=0.1,
    ).tracks[0]

    assert track.residual_delta_px == pytest.approx((2.5, -1.5))
    assert track.residual_log_scale == pytest.approx(0.0, abs=1e-12)


def test_tracked_motion_plotter_renders_two_normalized_axes():
    plotter = TrackedMotionPlotter(track_ids=[3], window_size=10, fps=10)
    camera = _motion([[1, 0, 2], [0, 1, 1]])
    for index in range(3):
        track = TrackMotion(
            track_id=3,
            center_px=(20.0, 30.0),
            center_normalized=(0.2, 0.3),
            box_size_px=(10.0, 12.0),
            dt_seconds=None if index == 0 else 0.1,
            observed_delta_px=None,
            camera_delta_px=None,
            residual_delta_px=None,
            residual_delta_normalized=None,
            cumulative_residual_normalized=(0.01 * index, -0.005 * index),
            residual_speed_px_s=None,
            residual_log_scale=None,
            residual_log_scale_per_second=None,
        )
        plotter.update(CameraMotionFrame(
            frame_index=index,
            timestamp=index / 10,
            frame_size=(100, 100),
            camera=camera,
            tracks=(track,),
        ))

    canvas = plotter.render()
    assert canvas is not None
    assert canvas.shape == (240, 500, 3)
    assert canvas.dtype == np.uint8
    plotter.clear()


def test_tracked_motion_plotter_can_show_per_frame_residual_instead_of_drift():
    plotter = TrackedMotionPlotter(track_ids=[3], signal="delta")
    track = TrackMotion(
        track_id=3,
        center_px=(20.0, 30.0),
        center_normalized=(0.2, 0.3),
        box_size_px=(10.0, 12.0),
        dt_seconds=0.1,
        observed_delta_px=(2.0, -1.0),
        camera_delta_px=(1.0, 1.0),
        residual_delta_px=(1.0, -2.0),
        residual_delta_normalized=(0.01, -0.02),
        cumulative_residual_normalized=(0.4, 0.5),
        residual_speed_px_s=22.36,
        residual_log_scale=0.0,
        residual_log_scale_per_second=0.0,
    )
    plotter.update(CameraMotionFrame(
        frame_index=1,
        timestamp=0.1,
        frame_size=(100, 100),
        camera=_motion([[1, 0, 1], [0, 1, 1]]),
        tracks=(track,),
    ))

    _, xs, ys = plotter._buffers[3]
    assert xs[-1] == pytest.approx(1.0)
    assert ys[-1] == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="cumulative.*delta"):
        TrackedMotionPlotter(signal="position")


def test_camera_motion_plotter_renders_pixels_and_three_angle_signals():
    plotter = CameraMotionPlotter(window_size=10, fps=10)
    camera = _motion(
        [[1, 0, 2], [0, 1, 1]],
        yaw_degrees=-0.2,
        pitch_degrees=0.1,
        roll_degrees=-0.05,
        angle_method="horizontal_fov_degrees",
        focal_length_px=(86.6, 86.6),
        horizontal_fov_degrees=60.0,
    )
    for index in range(3):
        plotter.update(CameraMotionFrame(
            frame_index=index,
            timestamp=index / 10,
            frame_size=(100, 100),
            camera=camera,
            tracks=(),
        ))

    canvas = plotter.render()
    assert canvas is not None
    assert canvas.shape == (240, 500, 3)
    assert canvas.dtype == np.uint8
    plotter.clear()


def test_tracked_motion_plotter_auto_selects_earliest_ids_not_backend_order():
    plotter = TrackedMotionPlotter(max_tracks=2)
    camera = _motion([[1, 0, 0], [0, 1, 0]])
    tracks = tuple(
        TrackMotion(
            track_id=track_id,
            center_px=(10.0, 10.0),
            center_normalized=(0.1, 0.1),
            box_size_px=(5.0, 5.0),
            dt_seconds=None,
            observed_delta_px=None,
            camera_delta_px=None,
            residual_delta_px=None,
            residual_delta_normalized=None,
            cumulative_residual_normalized=(0.0, 0.0),
            residual_speed_px_s=None,
            residual_log_scale=None,
            residual_log_scale_per_second=None,
        )
        for track_id in (9, 2, 5, 1)
    )
    plotter.update(CameraMotionFrame(
        frame_index=0,
        timestamp=0.0,
        frame_size=(100, 100),
        camera=camera,
        tracks=tracks,
    ))

    assert plotter.selected_track_ids == [1, 2]


# --- The face-tracking example: bundled diagnostic clips and motion exports ------------

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "face_tracking"


def _load_tracking_example():
    path = _EXAMPLE / "track_faces.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "clip", ["static_person_camera_moved.mp4", "static_camera_person_head_motion.mp4"])
def test_motion_diagnostic_clips_are_bundled_with_expected_video_properties(clip):
    path = _EXAMPLE / "data" / clip
    assert path.is_file()
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 720
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(24.0)
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 240
    finally:
        capture.release()


def _tracked_frame(frame_index, motion):
    meta = s2s.ResultMeta(frame_index=frame_index, timestamp=frame_index / 30.0, fps=30.0)
    result = s2s.Result(
        orig_img=np.zeros((8, 8, 3), dtype=np.uint8),
        task="track",
        instances=[
            s2s.Instance(box=np.array([1, 2, 7, 8], dtype=np.float32),
                         confidence=0.75, cls=0, id=5),
            s2s.Instance(box=None, id=9),                                # skipped: no box
            s2s.Instance(box=np.array([0, 0, 4, 4], dtype=np.float32)),  # skipped: no id
        ],
        meta=meta,
    )
    return s2s.FrameResult(result=result, meta=meta, motion=motion)


def test_tracking_example_derives_track_and_motion_csvs_from_video_results(tmp_path):
    example = _load_tracking_example()
    measured = _tracked_frame(3, {
        "camera": {
            "valid": True, "status": "ok", "dx_px": 2.0, "dy_px": -1.0,
            "rotation_degrees": 0.1, "scale": 1.0, "tracked_features": 20,
            "inlier_features": 18, "inlier_ratio": 0.9,
        },
        "tracks": [{
            "track_id": 5,
            "center_px": [4.0, 5.0],
            "center_normalized": [0.5, 0.625],
            "observed_delta_px": [3.0, 0.0],
            "camera_delta_px": [2.0, -1.0],
            "residual_delta_px": [1.0, 1.0],
            "residual_delta_normalized": [0.125, 0.125],
            "cumulative_residual_normalized": [0.25, 0.125],
            "residual_speed_px_s": 14.142,
            "residual_log_scale": 0.01,
            "residual_log_scale_per_second": 0.1,
        }],
    })
    without_motion = _tracked_frame(4, None)      # camera motion was off for this frame

    tracks_csv = tmp_path / "tracks.csv"
    ids = example.write_tracks_csv([measured, without_motion], tracks_csv)
    lines = tracks_csv.read_text(encoding="utf-8").strip().splitlines()
    assert ids == {5}
    assert len(lines) == 3  # header + one instance with both id and box per frame
    assert lines[1].startswith("3,0.1,5,1.0,2.0,7.0,8.0,0.75,0")

    camera_csv = tmp_path / "camera.csv"
    motion_csv = tmp_path / "motion.csv"
    example.write_motion_csvs([measured, without_motion], camera_csv, motion_csv)
    camera_lines = camera_csv.read_text(encoding="utf-8").strip().splitlines()
    motion_lines = motion_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(camera_lines) == 2 and ",True,ok,2.0,-1.0," in camera_lines[1]
    assert "yaw_degrees,pitch_degrees,roll_degrees" in camera_lines[0]
    assert len(motion_lines) == 2 and motion_lines[1].startswith("3,0.1,5,4.0,5.0")
    for column in ("raw_affine_residual_dx_px", "effective_camera_dx_px",
                   "stationary_adjustment_dx_px", "compensation_method"):
        assert column in motion_lines[0]


def test_tracking_example_keeps_unavailable_motion_blank_instead_of_zero(tmp_path):
    # Blank means "not measured"; zero would claim a measured stationary frame.
    example = _load_tracking_example()
    analyzer = CameraMotionAnalyzer(estimator=_Estimator([
        _motion(np.eye(2, 3), valid=False, status="initializing")]))
    track = s2s.Instance(box=np.array([40, 40, 60, 60], dtype=np.float32), id=1)
    motion = analyzer.update(np.zeros((100, 100, 3), np.uint8), [track], timestamp=0.0,
                             frame_index=0)
    frame = _tracked_frame(0, motion.to_dict())

    camera_csv = tmp_path / "camera.csv"
    motion_csv = tmp_path / "motion.csv"
    example.write_motion_csvs([frame], camera_csv, motion_csv)
    camera = dict(zip(*(line.split(",") for line in
                        camera_csv.read_text(encoding="utf-8").strip().splitlines())))
    face = dict(zip(*(line.split(",") for line in
                      motion_csv.read_text(encoding="utf-8").strip().splitlines())))

    assert camera["valid"] == "False" and camera["status"] == "initializing"
    assert camera["yaw_degrees"] == "" and camera["focal_length_x_px"] == ""
    assert face["track_id"] == "1" and face["center_x_px"] == "50.0"
    assert face["residual_dx_px"] == "" and face["residual_speed_px_s"] == ""
