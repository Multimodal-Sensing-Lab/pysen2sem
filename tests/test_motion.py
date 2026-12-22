"""Motion keypoint extraction and joint-angle unit consistency."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pysen2sem as s2s
from pysen2sem.signals import (
    extract_keypoint_sequence_2d, extract_keypoint_sequence_3d, add_pelvic_centroid,
    compute_all_joint_angles, joint_angles, compute_rom_angles,
    FACE_LANDMARK_TABLES, blink_rate, detect_blinks, eye_aspect_ratio,
    face_feature_sequence, face_window_summary, iris_position, mouth_aspect_ratio,
    mouth_movement,
)
from pysen2sem.signals.motion.features import (
    compute_joint_angle_2d, compute_joint_angle_3d,
)

DATA = Path(__file__).resolve().parent / "data"


def _frame_with_hips():
    return [{
        "frame_id": 0, "timestamp": 0.0,
        "instances": [{
            "id": 1,
            "keypoints": [
                {"id": 11, "x": 10.0, "y": 20.0, "confidence": 0.9},
                {"id": 12, "x": 30.0, "y": 20.0, "confidence": 0.9},
            ],
            "keypoints3D": [
                {"id": 11, "x": 1.0, "y": 2.0, "z": 3.0},
                {"id": 12, "x": 3.0, "y": 2.0, "z": 1.0},
            ],
        }],
    }]


def test_extract_pelvic_centroid_2d_no_keyerror():
    data = add_pelvic_centroid(_frame_with_hips(), "coco_wholebody")
    df = extract_keypoint_sequence_2d(data, keypoint_id=135)
    assert len(df) == 1
    assert df.iloc[0]["x"] == 20.0 and df.iloc[0]["y"] == 20.0


def test_extract_pelvic_centroid_3d_no_keyerror():
    data = add_pelvic_centroid(_frame_with_hips(), "coco_wholebody")
    df = extract_keypoint_sequence_3d(data, keypoint_id=135)
    assert len(df) == 1
    assert df.iloc[0]["x"] == 2.0 and df.iloc[0]["z"] == 2.0


# --- Joint angles are degrees everywhere ------------------------------------------
# Regression guard: compute_joint_angle_2d/3d once returned radians while
# joint_angles() converted to degrees and compute_all_joint_angles() did not, so the
# two public paths disagreed by a factor of 180/pi on identical geometry.

@pytest.mark.parametrize("fn, a, b, c, expected", [
    (compute_joint_angle_2d, (1, 0), (0, 0), (0, 1), 90.0),
    (compute_joint_angle_2d, (-1, 0), (0, 0), (1, 0), 180.0),
    (compute_joint_angle_2d, (1, 0), (0, 0), (1, 1), 45.0),
    (compute_joint_angle_3d, (1, 0, 0), (0, 0, 0), (0, 1, 0), 90.0),
    (compute_joint_angle_3d, (-1, 0, 0), (0, 0, 0), (1, 0, 0), 180.0),
])
def test_interior_angle_returns_degrees(fn, a, b, c, expected):
    assert fn(a, b, c) == pytest.approx(expected)


@pytest.mark.parametrize("fn, a, b, c", [
    (compute_joint_angle_2d, (0, 0), (0, 0), (1, 0)),
    (compute_joint_angle_3d, (0, 0, 0), (0, 0, 0), (1, 0, 0)),
])
def test_interior_angle_degenerate_segment_is_nan(fn, a, b, c):
    assert math.isnan(fn(a, b, c))


def test_joint_angles_and_dataframe_path_agree_in_degrees():
    # A right angle at the left elbow (shoulder 5, elbow 7, wrist 9).
    kps = [
        {"id": 5, "x": 0.0, "y": 0.0, "confidence": 1.0},
        {"id": 7, "x": 1.0, "y": 0.0, "confidence": 1.0},
        {"id": 9, "x": 1.0, "y": 1.0, "confidence": 1.0},
    ]
    per_frame = joint_angles(kps, joints=["leftElbow"])["leftElbow"]

    wide = pd.DataFrame([{"5_x": 0.0, "5_y": 0.0, "7_x": 1.0, "7_y": 0.0,
                         "9_x": 1.0, "9_y": 1.0}])
    sequence = compute_all_joint_angles(wide)["ang_2d_leftElbow"].iloc[0]

    assert per_frame == pytest.approx(90.0)
    assert sequence == pytest.approx(90.0)
    assert per_frame == pytest.approx(sequence)


# --- signals accept the predictor result objects, not only serialized dicts --------

def _right_angle_elbow_parts():
    """A right angle at the left elbow (COCO ids 5 shoulder, 7 elbow, 9 wrist)."""
    import pysen2sem as s2s

    dicts = [
        {"id": 5, "x": 0.0, "y": 0.0, "confidence": 1.0},
        {"id": 7, "x": 1.0, "y": 0.0, "confidence": 1.0},
        {"id": 9, "x": 1.0, "y": 1.0, "confidence": 1.0},
    ]
    keypoints = s2s.Keypoints(dicts, "COCO")
    instance = s2s.Instance(id=1, box=np.array([0, 0, 10, 10], np.float32),
                           keypoints=keypoints)
    result = s2s.Result(orig_img=np.zeros((32, 32, 3), np.uint8), instances=[instance],
                       task="pose", architecture="COCO")
    return dicts, keypoints, instance, result


def test_joint_angles_accepts_result_objects_and_dicts_alike():
    dicts, keypoints, instance, result = _right_angle_elbow_parts()
    for source in (dicts, keypoints, instance, result):
        got = joint_angles(source, joints=["leftElbow"])
        assert got["leftElbow"] == pytest.approx(90.0), f"failed for {type(source).__name__}"


def test_joint_angles_rejects_ambiguous_multi_instance_result():
    import pysen2sem as s2s

    _, _, instance, _ = _right_angle_elbow_parts()
    two = s2s.Result(orig_img=np.zeros((32, 32, 3), np.uint8),
                    instances=[instance, instance], task="pose", architecture="COCO")
    # Choosing a subject implicitly is exactly the class of bug this guards against.
    with pytest.raises(ValueError, match="one subject"):
        joint_angles(two, joints=["leftElbow"])


def test_joint_angles_rejects_unsupported_type():
    with pytest.raises(TypeError, match="Expected Keypoints"):
        joint_angles(42)


def test_rom_angles_accepts_an_instance():
    _, _, instance, _ = _right_angle_elbow_parts()
    # No hip keypoints present, so the result is empty -- but it must not raise.
    assert compute_rom_angles(instance) == {}


def test_rom_angles_are_degrees_and_use_neutral_offset():
    # Thigh (hip 11 -> knee 13) straight down, trunk reference at shoulder 5 straight
    # up: the raw hip angle is 180 deg, so flexion reads scale*180 + 180 == 0 at neutral.
    kps = [
        {"id": 11, "x": 0.0, "y": 0.0, "confidence": 1.0},
        {"id": 5, "x": 0.0, "y": -1.0, "confidence": 1.0},
        {"id": 13, "x": 0.0, "y": 1.0, "confidence": 1.0},
    ]
    out = compute_rom_angles(kps, movements=["leftHipFlexion"])
    assert out["leftHipFlexion"] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Face signals: landmark geometry and per-face sequences
# --------------------------------------------------------------------------- #

def _face_points(layout, eye_open=2.0, mouth=(3.0, 5.0), iris=(6.5, 1.0), angle=0.0):
    """Synthetic landmarks with closed-form measures.

    Each eye is 10 px wide with its lids ``eye_open`` above and below the corner line,
    so EAR = (2*2*eye_open) / (2*10) = eye_open / 5. The mouth is 40 px wide with the
    inner lips ``mouth[0]`` above and ``mouth[1]`` below the midline, so MAR =
    sum(mouth) / 40. The iris sits at ``iris`` relative to the image-left eye corner, so
    its position is (iris_x / 10, iris_y / 10). Everything is rotated by ``angle``.
    """
    table = FACE_LANDMARK_TABLES[layout]
    pts = {}
    for eye, x0 in (("right_eye", 0.0), ("left_eye", 30.0)):
        p1, p2, p3, p4, p5, p6 = table[eye]
        pts[p1], pts[p4] = (x0, 0.0), (x0 + 10.0, 0.0)
        pts[p2], pts[p6] = (x0 + 3.0, -eye_open), (x0 + 3.0, eye_open)
        pts[p3], pts[p5] = (x0 + 7.0, -eye_open), (x0 + 7.0, eye_open)
    for eye, x0 in (("right_iris", 0.0), ("left_iris", 30.0)):
        if eye in table:
            centre, a, b = table[eye]
            pts[a], pts[b] = (x0, 0.0), (x0 + 10.0, 0.0)
            pts[centre] = (x0 + iris[0], iris[1])
    left, right = table["mouth_corners"]
    upper, lower = table["mouth_opening"]
    pts[left], pts[right] = (0.0, 30.0), (40.0, 30.0)
    pts[upper], pts[lower] = (20.0, 30.0 - mouth[0]), (20.0, 30.0 + mouth[1])
    c, s = math.cos(angle), math.sin(angle)
    return [{"id": i, "x": c * x - s * y + 100.0, "y": s * x + c * y + 100.0}
            for i, (x, y) in pts.items()]


def _mesh(layout="FACEMESH", **kwargs):
    return s2s.Keypoints(_face_points(layout, **kwargs), layout)


class TestFaceGeometry:
    @pytest.mark.parametrize("layout", ["FACEMESH", "WHOLEBODY"])
    def test_closed_form_values_in_both_layouts(self, layout):
        mesh = _mesh(layout, eye_open=1.5, mouth=(3.0, 5.0))
        ear = eye_aspect_ratio(mesh)
        assert ear["left"] == pytest.approx(0.3) and ear["right"] == pytest.approx(0.3)
        assert ear["mean"] == pytest.approx(0.3)
        assert mouth_aspect_ratio(mesh) == pytest.approx(0.2)

    def test_iris_position_in_eye_widths(self):
        pos = iris_position(_mesh(iris=(6.5, 1.0)))
        assert pos["x"] == pytest.approx(0.65) and pos["y"] == pytest.approx(0.1)
        assert pos["left_x"] == pytest.approx(pos["right_x"])

    def test_measures_are_rotation_invariant(self):
        upright = _mesh(eye_open=1.2, iris=(4.0, -0.5))
        tilted = _mesh(eye_open=1.2, iris=(4.0, -0.5), angle=math.radians(35))
        assert eye_aspect_ratio(tilted)["mean"] == pytest.approx(eye_aspect_ratio(upright)["mean"])
        assert mouth_aspect_ratio(tilted) == pytest.approx(mouth_aspect_ratio(upright))
        assert iris_position(tilted)["x"] == pytest.approx(0.4)

    def test_real_face_meshes_match_the_reference_implementation(self):
        # Two MediaPipe meshes from the bundled selfie, with the values the thesis-branch
        # EyeOpenness / MouthOpenness / GazeDescriptor gave on the same points.
        fixture = json.loads((DATA / "facemesh_selfie.json").read_text(encoding="utf-8"))
        for face in fixture["faces"]:
            mesh = s2s.Keypoints([{"id": i, "x": x, "y": y}
                                 for i, (x, y) in enumerate(face["points"])], "FACEMESH")
            expected = face["expected"]
            ear, iris = eye_aspect_ratio(mesh), iris_position(mesh)
            assert ear["left"] == pytest.approx(expected["ear_left"], abs=1e-12)
            assert ear["right"] == pytest.approx(expected["ear_right"], abs=1e-12)
            assert mouth_aspect_ratio(mesh) == pytest.approx(expected["mar"], abs=1e-12)
            assert iris["x"] == pytest.approx(expected["iris_x"], abs=1e-12)
            assert iris["y"] == pytest.approx(expected["iris_y"], abs=1e-12)

    def test_instances_results_and_dicts_are_accepted(self):
        face = s2s.Instance(keypoints=_mesh())
        one = s2s.Result(orig_img=None, task="face", instances=[face])
        dicts = _face_points("FACEMESH")
        assert eye_aspect_ratio(face) == eye_aspect_ratio(one) == \
            eye_aspect_ratio(dicts, layout="FACEMESH")
        assert eye_aspect_ratio(s2s.Instance()) == {"left": None, "right": None, "mean": None}
        assert mouth_aspect_ratio(s2s.Instance()) is None

    def test_layout_errors_are_explicit(self):
        dicts = _face_points("FACEMESH")
        with pytest.raises(ValueError, match="carry no layout"):
            eye_aspect_ratio(dicts)
        with pytest.raises(ValueError, match="contradicts"):
            eye_aspect_ratio(_mesh(), layout="WHOLEBODY")
        with pytest.raises(ValueError, match="No face landmarks"):
            eye_aspect_ratio(dicts, layout="COCO")
        with pytest.raises(ValueError, match="no iris points"):
            iris_position(_mesh("WHOLEBODY"))
        two = s2s.Result(orig_img=None, task="face",
                        instances=[s2s.Instance(keypoints=_mesh())] * 2)
        with pytest.raises(ValueError, match="one face"):
            eye_aspect_ratio(two)

    def test_missing_points_give_none(self):
        partial = [kp for kp in _face_points("FACEMESH") if kp["id"] != 33]
        ear = eye_aspect_ratio(partial, layout="FACEMESH")
        assert ear["right"] is None and ear["left"] is not None and ear["mean"] is None


ABSENT = "absent"


def _run(ears, fps=30.0, ids=(1,), times=None, mars=None, yaws=None, expressions=None):
    """A synthetic Video run: per frame one face per id.

    ``ears[i]`` is the first face's EAR; ``None`` means no face mesh and ``ABSENT``
    means the face is not in the frame. Other ids have open eyes.
    """
    frames = []
    times = np.arange(len(ears)) / fps if times is None else times
    for index, t in enumerate(times):
        faces = []
        for face_id in ids:
            ear = ears[index] if face_id == ids[0] else 0.3
            if ear == ABSENT:
                continue
            mar = mars[index] if mars is not None else 0.1
            mesh = None if ear is None else _mesh(eye_open=5.0 * ear, mouth=(0.0, 40.0 * mar))
            faces.append(s2s.Instance(
                id=face_id, box=np.array([0, 0, 50, 50], np.float32), keypoints=mesh,
                orientation={"yaw": yaws[index] if yaws is not None else 1.0,
                             "pitch": 2.0, "roll": 3.0},
                expression=({"label": expressions[index], "confidence": 1.0, "scores": {}}
                            if expressions is not None else None)))
        meta = s2s.ResultMeta(frame_index=index, timestamp=float(t))
        frames.append(s2s.FrameResult(
            result=s2s.Result(orig_img=None, instances=[], task="track", meta=meta),
            faces=s2s.Result(orig_img=None, instances=faces, task="face",
                            architecture="FACEMESH")))
    return s2s.VideoResults(frames)


# A scenario run through the thesis-branch BlinkDetector / MouthMovement /
# FaceTemporalAggregator (Multimodal-Sensing-Lab/physiotrack@3d5dd33, driven like its
# analysis pipeline): closures at the start, too short, long, cut by a missing mesh,
# after a missing mesh, and after the face left the view.
C, O = 0.1, 0.3
SCENARIO = ([C] * 4 + [O] * 5 + [C] * 2 + [O] * 4 + [C] * 20 + [O] * 3 + [C] * 3 + [None]
            + [C] * 3 + [O] * 2 + [ABSENT] * 3 + [C] * 5 + [O] * 3)
THESIS_BLINKS = [(4, 4 / 30), (35, 20 / 30), (45, 3 / 30), (55, 5 / 30)]  # (reopen frame, s)


class TestBlinks:
    """``method="threshold"``, the rule of the thesis validation, and what both methods share."""

    def test_matches_the_reference_implementation(self):
        blinks = detect_blinks(_run(SCENARIO), method="threshold")
        assert (blinks.end * 30).round().astype(int).tolist() == [f for f, _ in THESIS_BLINKS]
        assert blinks.duration.tolist() == pytest.approx([d for _, d in THESIS_BLINKS])
        assert (blinks.min_ear == C).all()
        assert blinks.depth.isna().all()            # the threshold rule measures no depth

    def test_rate_counts_the_frames_the_face_was_present(self):
        present = sum(e != ABSENT for e in SCENARIO)
        rate = blink_rate(_run(SCENARIO), method="threshold")
        assert rate == pytest.approx(4 / (present / 30.0 / 60.0))
        for method in ("adaptive", "threshold"):
            assert math.isnan(blink_rate(_run([0.3]), method=method))

    def test_agrees_with_an_independent_find_peaks_implementation(self, rng):
        from scipy.signal import find_peaks

        for _ in range(20):
            lengths = rng.randint(1, 25, size=8).tolist()
            ear = [O] * int(rng.randint(3, 20))
            for n in lengths:
                ear += [C] * n + [O] * int(rng.randint(3, 20))
            ear = np.array(ear)
            ear[ear > 0.2] += rng.uniform(0.0, 0.05, size=(ear > 0.2).sum())  # open-eye noise
            # Oracle: closures are flat-topped peaks of -EAR; their plateau is the run.
            _, props = find_peaks(-ear, height=-0.22, plateau_size=1)
            expected = props["plateau_sizes"][props["plateau_sizes"] >= 3] / 30.0
            got = detect_blinks(_run(ear.tolist()), method="threshold")
            assert got.duration.to_numpy() == pytest.approx(expected)

    def test_subsampled_video_keeps_its_blinks(self):
        # Video(fps=20) on a 30 fps source keeps frames 1,2,3,5,6,8,...: uneven steps
        # must not be mistaken for gaps.
        ear = [O] * 10 + [C] * 4 + [O] * 10 + [C] * 3 + [O] * 10
        times = np.array([i + i // 2 for i in range(len(ear))]) / 30.0
        assert len(detect_blinks(_run(ear, times=times), method="threshold")) == 2

    def test_faces_are_followed_by_id(self):
        run = _run([O] * 5 + ([C] * 5 + [O] * 5) * 3, ids=(4, 9))
        for method in ("adaptive", "threshold"):
            assert len(detect_blinks(run, detection_id=4, method=method)) == 3
            assert len(detect_blinks(run, detection_id=9, method=method)) == 0
            with pytest.raises(ValueError, match="pass detection_id"):
                detect_blinks(run, method=method)

    def test_iterators_are_accepted(self):
        run = _run(SCENARIO)
        assert blink_rate(iter(run)) == pytest.approx(blink_rate(run))
        assert len(detect_blinks((frame for frame in run), method="threshold")) == 4

    def test_parameters_and_timestamps_are_validated(self):
        with pytest.raises(ValueError, match="threshold must be greater"):
            detect_blinks(_run(SCENARIO), method="threshold", threshold=0)
        with pytest.raises(ValueError, match="min_closed_frames must be"):
            blink_rate(_run(SCENARIO), method="threshold", min_closed_frames=0)
        record = _run([O, C]).to_dict_list()
        record[1]["timestamp"] = None
        with pytest.raises(ValueError, match="no timestamp"):
            detect_blinks(record)

    def test_frames_must_be_in_capture_order(self):
        backwards = _run([O] * 4, times=np.array([0.0, 0.1, 0.05, 0.2]))
        with pytest.raises(ValueError, match="capture order"):
            detect_blinks(backwards)
        record = _run([O] * 4).to_dict_list()
        record[2]["frame_id"] = record[1]["frame_id"]           # a repeated frame
        with pytest.raises(ValueError, match="capture order"):
            mouth_movement(record)
        with pytest.raises(ValueError, match="capture order"):
            face_window_summary(record[::-1])


def _blinking(onsets, open_level=0.3, depth=0.6, duration=0.25, fps=30.0, seconds=8.0):
    """An EAR series with one smooth dip of ``depth`` (fraction of the open level) per onset."""
    t = np.arange(int(round(seconds * fps))) / fps
    ear = np.full(t.size, float(open_level))
    for onset in onsets:
        phase = (t - onset) / duration
        inside = (phase >= 0) & (phase <= 1)
        ear[inside] -= open_level * depth * np.sin(np.pi * phase[inside]) ** 2
    return ear


class TestAdaptiveBlinks:
    """``method="adaptive"``: dips below the open-eye level of the same face."""

    ONSETS = (1.0, 2.5, 4.0, 6.2)

    def test_finds_the_blinks_of_wide_and_narrow_eyes(self):
        # Wide eyes never fall below 0.22 and narrow eyes never rise above it, so the
        # fixed threshold finds no blink in either face. The dips are the same.
        for open_level in (0.55, 0.30, 0.18):
            run = _run(_blinking(self.ONSETS, open_level).tolist())
            blinks = detect_blinks(run)
            assert len(blinks) == 4
            # A dip starts where 30 % of it is travelled, shortly after its onset.
            assert blinks.start.to_numpy() == pytest.approx(
                np.array(self.ONSETS) + 0.035, abs=0.02)
        for open_level in (0.55, 0.18):
            run = _run(_blinking(self.ONSETS, open_level).tolist())
            assert len(detect_blinks(run, method="threshold")) == 0

    def test_reports_times_depth_and_deepest_closure(self):
        ear = _blinking(self.ONSETS, open_level=0.3, depth=0.6)
        blinks = detect_blinks(_run(ear.tolist()), method="adaptive")
        assert list(blinks.columns) == ["start", "end", "duration", "min_ear", "depth"]
        assert (blinks.end - blinks.start).to_numpy() == pytest.approx(blinks.duration.to_numpy())
        # The dip lasts 0.25 s from the open level and back; the part below the 30 %
        # level is shorter.
        assert blinks.duration.to_numpy() == pytest.approx([7 / 30] * 4)
        assert blinks.min_ear.to_numpy() == pytest.approx([0.12] * 4, abs=0.005)
        assert blinks.depth.to_numpy() == pytest.approx([0.6] * 4, abs=0.05)
        # start is the first frame of the dip and end the first frame after it
        for first, after in np.round(blinks[["start", "end"]].to_numpy() * 30).astype(int):
            assert ear[first - 1] == pytest.approx(0.3) and ear[first] < 0.3
            assert ear[after - 1] < 0.3 and ear[after] == pytest.approx(0.3)

    def test_shallow_dips_are_not_blinks(self):
        run = _run(_blinking(self.ONSETS, depth=0.2).tolist())
        assert len(detect_blinks(run, method="adaptive")) == 0
        assert len(detect_blinks(run, method="adaptive", min_depth=0.15)) == 4

    def test_long_closures_and_level_changes_are_not_blinks(self):
        closure = _blinking([2.0], duration=1.5)            # eyes shut for over a second
        assert len(detect_blinks(_run(closure.tolist()), method="adaptive")) == 0
        t = np.arange(240) / 30.0                           # the head turns: EAR halves in 4 s
        drift = 0.4 - 0.2 * np.clip((t - 2.0) / 4.0, 0, 1)
        assert len(detect_blinks(_run(drift.tolist()), method="adaptive")) == 0
        # The eyes close and stay closed, or open and stay open: the EAR does not return.
        for before, after in ((0.4, 0.1), (0.1, 0.4)):
            step = np.where(t < 4.0, before, after)
            assert len(detect_blinks(_run(step.tolist()), method="adaptive")) == 0
        # A blink right after such a change is still found.
        step = np.where(t < 2.0, 0.4, 0.25) * _blinking([5.0], open_level=1.0)
        blinks = detect_blinks(_run(step.tolist()), method="adaptive")
        assert blinks.start.round(1).tolist() == [5.0]

    def test_a_gap_interrupts_a_blink(self):
        ear = _blinking(self.ONSETS).tolist()
        ear[33] = None                                      # no mesh inside the first dip
        for i in range(124, 127):
            ear[i] = ABSENT                                 # the face leaves during the third
        blinks = detect_blinks(_run(ear), method="adaptive")
        assert blinks.start.round(2).tolist() == [2.53, 6.23]

    def test_a_dip_at_the_edge_of_the_record_is_not_confirmed(self):
        # No frame before the first dip and none after the last: the eye is not seen
        # open on that side, so the dip is not counted.
        ear = _blinking((-0.1, 2.0, 7.9)).tolist()
        assert detect_blinks(_run(ear), method="adaptive").start.round(2).tolist() == [2.03]

    def test_blinks_are_in_time_order_and_never_share_a_frame(self, rng):
        # Dips of different depths, some of them close together, with landmark noise.
        onsets = np.sort(rng.uniform(0.5, 28.0, size=40))
        t = np.arange(900) / 30.0
        ear = np.full(t.size, 0.3)
        for onset, depth in zip(onsets, rng.uniform(0.3, 0.9, size=40)):
            phase = (t - onset) / 0.25
            inside = (phase >= 0) & (phase <= 1)
            ear[inside] -= 0.3 * depth * np.sin(np.pi * phase[inside]) ** 2
        ear = np.clip(ear + rng.normal(0.0, 0.01, size=t.size), 0.01, None)
        blinks = detect_blinks(_run(ear.tolist()), method="adaptive")
        assert len(blinks) > 10
        assert (blinks.start.to_numpy()[1:] >= blinks.end.to_numpy()[:-1] - 1e-9).all()

    def test_does_not_depend_on_the_frame_rate(self):
        counts, durations = [], []
        for fps in (15.0, 25.0, 30.0, 60.0, 120.0):
            ear = _blinking(self.ONSETS, fps=fps)
            blinks = detect_blinks(_run(ear.tolist(), fps=fps), method="adaptive")
            counts.append(len(blinks))
            durations.append(blinks.duration.mean())
        assert counts == [4] * 5
        # From 25 fps the measured duration is stable. At 15 fps a dip of 0.25 s is four
        # frames and the five-frame smoothing widens it.
        assert max(durations[1:]) - min(durations[1:]) < 0.05
        assert durations[0] < 0.35

    def test_noise_on_the_open_eye_gives_no_blink(self, rng):
        ear = 0.3 + rng.normal(0.0, 0.015, size=600)       # 5 % landmark noise, 20 s
        assert len(detect_blinks(_run(ear.tolist()), method="adaptive")) == 0
        ear = _blinking(self.ONSETS) + rng.normal(0.0, 0.01, size=240)
        assert len(detect_blinks(_run(ear.tolist()), method="adaptive")) == 4

    def test_rate_and_window_summary_take_the_method(self):
        ear = _blinking(self.ONSETS, open_level=0.55)
        run = _run(ear.tolist())
        assert blink_rate(run, method="threshold") == 0.0
        assert blink_rate(run) == pytest.approx(4 / (8.0 / 60.0))
        summary = face_window_summary(run, window=2.0)
        assert face_window_summary(run, window=2.0, method="threshold").blink_events.max() == 0
        assert face_window_summary(run, window=2.0, min_depth=0.9).blink_events.max() == 0
        # Each blink is counted on the frame it ends, in every 2 s window that holds it.
        ends = np.round(detect_blinks(run, method="adaptive").end.to_numpy() * 30).astype(int)
        for end in ends:
            assert summary.blink_events[end] - summary.blink_events[end - 1] == 1
        assert summary.blink_events.max() == 2              # 1.0 s and 2.5 s share a window

    def test_short_runs_give_no_blink(self):
        assert detect_blinks(_run([O, C, O]), method="adaptive").empty
        assert detect_blinks(_run([O]), method="adaptive").empty
        assert list(detect_blinks(_run([O]), method="adaptive").columns)[-1] == "depth"

    def test_parameters_are_validated(self):
        run = _run(SCENARIO)
        with pytest.raises(ValueError, match="method must be one of"):
            detect_blinks(run, method="peaks")
        with pytest.raises(ValueError, match="min_depth must be between"):
            detect_blinks(run, min_depth=0)
        with pytest.raises(ValueError, match="min_depth must be between"):
            blink_rate(run, method="adaptive", min_depth=1.0)
        with pytest.raises(ValueError, match="method must be one of"):
            face_window_summary(run, method="other")

    def test_the_default_method_is_adaptive(self):
        run = _run(_blinking(self.ONSETS, open_level=0.55).tolist())
        assert len(detect_blinks(run)) == 4
        assert detect_blinks(run).equals(detect_blinks(run, method="adaptive", min_depth=0.35))
        assert blink_rate(run) == blink_rate(run, method="adaptive")
        assert face_window_summary(run).equals(face_window_summary(run, method="adaptive"))

    def test_both_methods_return_the_same_columns(self):
        columns = ["start", "end", "duration", "min_ear", "depth"]
        for run in (_run(SCENARIO), _run([O])):
            for method in ("adaptive", "threshold"):
                assert list(detect_blinks(run, method=method).columns) == columns

    def test_a_setting_of_the_other_method_is_rejected(self):
        # A call written for the threshold rule must not silently run the adaptive
        # method, and the other way round.
        run = _run(SCENARIO)
        for call in (detect_blinks, blink_rate, face_window_summary):
            with pytest.raises(ValueError, match="settings of method='threshold'"):
                call(run, threshold=0.2)
            with pytest.raises(ValueError, match="settings of method='threshold'"):
                call(run, min_closed_frames=2)
            with pytest.raises(ValueError, match="setting of method='adaptive'"):
                call(run, method="threshold", min_depth=0.3)
        assert len(detect_blinks(run, method="threshold", threshold=0.2,
                                 min_closed_frames=2)) == 5
        with pytest.raises(TypeError):                      # settings are keyword-only
            detect_blinks(run, None, 0.22)
        with pytest.raises(TypeError):
            face_window_summary(run, 5.0, 0.22)


class TestMouthMovement:
    def test_matches_the_reference_definition(self):
        # |MAR_t - MAR_prev| and its backward rate; 0 on the first frame and after a gap.
        mars = [0.1, 0.2, 0.4, 0.4, 0.1, 0.1, 0.3, 0.2]
        ears = [O, O, O, O, O, None, O, O]
        out = mouth_movement(_run(ears, mars=mars))
        assert out.mar_movement.tolist()[:5] == pytest.approx([0.0, 0.1, 0.2, 0.0, 0.3])
        assert out.mar_velocity.tolist()[:5] == pytest.approx([0.0, 3.0, 6.0, 0.0, 9.0])
        assert math.isnan(out.mar_movement[5])
        assert out.mar_movement.tolist()[6:] == pytest.approx([0.0, 0.1])

    def test_velocity_uses_the_actual_frame_times(self, rng):
        times = np.cumsum(rng.uniform(0.025, 0.045, size=40))
        mars = 0.3 + 0.1 * np.sin(times)
        out = mouth_movement(_run([O] * 40, times=times, mars=mars))
        expected = np.abs(np.diff(mars)) / np.diff(times)
        assert out.mar_velocity.to_numpy()[1:] == pytest.approx(expected)


class TestWindowSummary:
    def test_matches_the_reference_aggregator(self):
        yaws = [float(i % 7) - 3.0 for i in range(len(SCENARIO))]
        labels = [["Neutral", "Happiness", "Happiness"][i % 3] for i in range(len(SCENARIO))]
        mars = [round(0.1 + 0.3 * abs(math.sin(i / 3.0)), 4) for i in range(len(SCENARIO))]
        summary = face_window_summary(_run(SCENARIO, yaws=yaws, mars=mars,
                                           expressions=labels), window=0.5,
                                      method="threshold")
        assert len(summary) == sum(e != ABSENT for e in SCENARIO)
        assert summary.window_frames.max() == 15            # round(0.5 s * 30 fps)
        # The window restarts when the face leaves the view (frames 47-49).
        after = summary[summary.frame == 50].iloc[0]
        assert after.window_frames == 1 and after.yaw_mean == pytest.approx(yaws[50])
        # The 15-frame window ending at frame 45 holds the reopening frames 35 and 45.
        row = summary[summary.frame == 45].iloc[0]
        assert row.blink_events == 2 and row.dominant_expression == "Happiness"
        window = [e for e in SCENARIO[31:46] if e is not None]
        assert row.ear_mean == pytest.approx(np.mean(window))
        assert row.ear_std == pytest.approx(np.std(window))
        assert (row.yaw_min, row.yaw_max) == (-3.0, 3.0)

    def test_untracked_faces_are_not_summarised(self):
        run = _run([O] * 5)
        for frame in run:
            frame.faces.instances = [f.replace(id=None) for f in frame.faces]
        assert face_window_summary(run).empty
        with pytest.raises(ValueError, match="window"):
            face_window_summary(run, window=0)


def test_face_feature_sequence_tabulates_every_face():
    df = face_feature_sequence(_run([O, C, O], ids=(1, 2)))
    assert len(df) == 6 and df.frame.tolist() == [0, 0, 1, 1, 2, 2]
    assert set(df.detection_id) == {1, 2}
    face1 = df[df.detection_id == 1]
    assert face1.ear.tolist() == pytest.approx([O, C, O])
    assert face1.mar.tolist() == pytest.approx([0.1] * 3)
    assert face1.iris_x.tolist() == pytest.approx([0.65] * 3)
    assert (face1[["x1", "y1", "x2", "y2"]].to_numpy() == [0, 0, 50, 50]).all()
    assert (df.yaw == 1.0).all() and df.expression.isna().all()
    assert face_feature_sequence(_run([])).empty
