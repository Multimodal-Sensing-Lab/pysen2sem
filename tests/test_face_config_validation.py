"""Validation of finite configuration values and frame rates."""

import pytest
from physiotrack.face import FaceAnalysis, FaceAnalysisConfig


@pytest.mark.parametrize("field", ["blink_threshold", "temporal_window_sec"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 0.0, -1.0])
def test_rejects_invalid_positive_parameter(field, value):
    with pytest.raises(ValueError, match=field):
        FaceAnalysisConfig(**{field: value}).validate()


@pytest.mark.parametrize("value", [0, -1, 1.5, 3.0, True, False, float("nan"), float("inf")])
def test_requires_positive_integer_closed_frame_count(value):
    with pytest.raises(ValueError, match="min_closed_frames"):
        FaceAnalysisConfig(min_closed_frames=value).validate()


@pytest.mark.parametrize("threshold,window,frames", [(0.22, 5.0, 3), (0.01, 0.5, 1), (0.5, 10.0, 5)])
def test_accepts_valid_configuration(threshold, window, frames):
    FaceAnalysisConfig(blink_threshold=threshold, temporal_window_sec=window,
                       min_closed_frames=frames).validate()


def detection_only_config():
    return FaceAnalysisConfig(tracking=False, head_pose=False, landmarks=False,
                              quality=False, eyes=False, blink=False, gaze=False,
                              gaze_estimation=False, mouth=False, mouth_motion=False,
                              emotion=False, regions=False, temporal=False)


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), -float("inf"), 0.0, -1.0])
def test_rejects_invalid_fps(fps):
    with pytest.raises(ValueError, match="fps"):
        FaceAnalysis(detector=object(), config=detection_only_config(), fps=fps)


@pytest.mark.parametrize("fps", [None, 1, 25.0, 29.97])
def test_accepts_valid_fps(fps):
    pipeline = FaceAnalysis(detector=object(), config=detection_only_config(), fps=fps)
    assert pipeline.fps == fps
