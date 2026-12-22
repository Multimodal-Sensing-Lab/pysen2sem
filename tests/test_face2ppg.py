"""Face2PPG: GREEN and LAB methods, geometric face normalization and the offline pipeline."""
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse

from pysen2sem.signals import (DETREND_CUTOFF, GREEN, LAB, RPPG_METHODS, Face2PPG,
                               FaceNormalizer, HeartRateEstimator, benchmark_rppg_methods, bvp_to_hr,
                               detrend_advanced, extend_landmarks, face_color_means,
                               face_oval_crop, landmarks68_from_mesh, rgb_to_bvp, rgb_to_hr,
                               select_lobe, spectral_lobes)
from pysen2sem.signals.ppg.face_normalization import _FACEMESH_TO_68, _TRIANGLES

from _synth import synth_rgb


# --------------------------------------------------------------------------- methods
class TestGreenAndLab:
    def test_registry_holds_the_six_methods(self):
        assert set(RPPG_METHODS) == {"POS", "CHROM", "LGI", "OMIT", "GREEN", "LAB"}

    def test_green_is_the_green_row(self):
        rgb, _ = synth_rgb()
        np.testing.assert_array_equal(GREEN(30).apply(rgb), rgb[1])

    def test_lab_reference_colors(self):
        # a* of the sRGB primaries and of gray, from the standard conversion (D65).
        colors = np.array([[255, 0, 0], [0, 255, 0], [128, 128, 128]], dtype=float).T
        a_star = LAB(30).apply(colors)
        assert a_star[0] == pytest.approx(80.1, abs=0.3)
        assert a_star[1] == pytest.approx(-86.2, abs=0.3)
        assert a_star[2] == pytest.approx(0.0, abs=0.05)

    @pytest.mark.parametrize("method,filtering", [(m, "post") for m in sorted(RPPG_METHODS)]
                             + [("OMIT", "pre"), ("GREEN", "pre")])
    def test_every_method_recovers_the_heart_rate(self, method, filtering):
        rgb, _ = synth_rgb(hr_bpm=72.0, fps=30.0, seconds=30.0)
        bvp = rgb_to_bvp(rgb, 30.0, method, filtering=filtering)
        hr, _ = bvp_to_hr(bvp, 30.0)
        assert bvp.shape == (rgb.shape[1],)
        assert np.median(hr) == pytest.approx(72.0, abs=1.5)

    def test_benchmark_scores_the_six_methods(self):
        rgb, _ = synth_rgb(hr_bpm=72.0, fps=30.0, seconds=25.0)
        scores = benchmark_rppg_methods(rgb, 30.0, ref_hr_bpm=72.0)
        assert set(scores) == set(RPPG_METHODS)
        assert all(score["AE"] < 3.0 for score in scores.values())

    @pytest.mark.parametrize("method", ["GREEN", "LAB"])
    def test_online_estimator_accepts_the_new_methods(self, method):
        rgb, _ = synth_rgb(hr_bpm=72.0, fps=30.0, seconds=15.0)
        estimator = HeartRateEstimator(method, fps=30.0, window_sec=10.0)
        for r, g, b in rgb.T:
            estimator.push_rgb(r, g, b)
        assert estimator.hr == pytest.approx(72.0, abs=3.0)

    @pytest.mark.parametrize("method", ["POS", "CHROM", "LGI", "LAB"])
    def test_pre_filtering_is_refused_where_the_color_level_is_needed(self, method):
        rgb, _ = synth_rgb()
        with pytest.raises(ValueError, match="color level"):
            rgb_to_bvp(rgb, 30.0, method, filtering="pre")


class TestRgbToBvp:
    def test_gaps_take_the_last_valid_sample(self):
        rgb, _ = synth_rgb(seconds=20.0)
        holed = rgb.copy()
        holed[:, :3] = np.nan            # no face at the start
        holed[:, 200:204] = np.nan       # a short loss in the middle
        bvp = rgb_to_bvp(holed, 30.0, "POS")
        assert np.isfinite(bvp).all()
        hr, _ = bvp_to_hr(bvp, 30.0)
        assert np.median(hr) == pytest.approx(72.0, abs=1.5)

    def test_rejects_bad_input(self):
        rgb, _ = synth_rgb()
        with pytest.raises(ValueError, match="Unknown rPPG method"):
            rgb_to_bvp(rgb, 30.0, "PCA")
        with pytest.raises(ValueError, match="filtering"):
            rgb_to_bvp(rgb, 30.0, "POS", filtering="both")
        with pytest.raises(ValueError, match="shape"):
            rgb_to_bvp(rgb.T, 30.0, "POS")
        with pytest.raises(ValueError, match="no valid sample"):
            rgb_to_bvp(np.full((3, 100), np.nan), 30.0, "POS")

    def test_method_name_is_case_insensitive(self):
        rgb, _ = synth_rgb()
        np.testing.assert_allclose(rgb_to_bvp(rgb, 30.0, "omit"), rgb_to_bvp(rgb, 30.0, "OMIT"))


class TestRgbToHr:
    def test_recording_scope_is_the_two_steps(self):
        rgb, _ = synth_rgb(seconds=30.0)
        hr, times = rgb_to_hr(rgb, 30.0, "OMIT")
        expected, centers = bvp_to_hr(rgb_to_bvp(rgb, 30.0, "OMIT"), 30.0)
        np.testing.assert_array_equal(hr, expected)
        np.testing.assert_array_equal(times, centers)

    @pytest.mark.parametrize("method", sorted(RPPG_METHODS))
    def test_window_scope_finds_the_heart_rate(self, method):
        rgb, _ = synth_rgb(hr_bpm=84.0, seconds=30.0)
        hr, times = rgb_to_hr(rgb, 30.0, method, scope="window")
        recording, centers = rgb_to_hr(rgb, 30.0, method)
        assert len(hr) == len(recording) == 21            # 30 s, windows of 10 s every second
        np.testing.assert_array_equal(times, centers)
        assert np.median(hr) == pytest.approx(84.0, abs=1.5)

    def test_window_scope_converts_and_filters_each_window(self):
        rgb, _ = synth_rgb(seconds=30.0, seed=3)
        hr, _ = rgb_to_hr(rgb, 30.0, "OMIT", scope="window")
        for index in (0, 7, 20):
            start = index * 30
            window, _ = bvp_to_hr(rgb_to_bvp(rgb[:, start:start + 300], 30.0, "OMIT"), 30.0)
            assert hr[index] == window[0]

    def test_window_scope_detrends_a_window_more_strongly(self):
        # The smoothing parameter of the detrending is N / 10: a window of 10 s loses a
        # larger part of a slow pulse (48 bpm) than a recording of 60 s.
        fps, t = 30.0, np.arange(1800) / 30.0
        slow = np.sin(2 * np.pi * 0.8 * t)
        whole = detrend_advanced(slow, 10, "Tarvainen")[750:1050].std()
        window = detrend_advanced(slow[750:1050], 10, "Tarvainen").std()
        assert window < 0.6 * whole

    def test_detrend_cutoff_halves_the_amplitude_at_the_cutoff(self):
        # GREEN returns the green row, and the wide band leaves 1 Hz to the detrending.
        for fps, seconds in ((30.0, 10.0), (30.0, 60.0), (60.0, 10.0), (20.0, 30.0)):
            t = np.arange(int(fps * seconds)) / fps
            wave = np.sin(2 * np.pi * 1.0 * t)
            pulse = rgb_to_bvp(np.vstack([wave, wave, wave]) + 100.0, fps, "GREEN",
                               band=(0.05, 8.0), detrend_cutoff=1.0)
            middle = slice(len(t) // 3, 2 * len(t) // 3)
            assert pulse[middle].std() / wave[middle].std() == pytest.approx(0.5, abs=0.02)

    def test_default_detrending_does_not_depend_on_length_or_frame_rate(self):
        def gain(fps, seconds, **options):
            t = np.arange(int(fps * seconds)) / fps
            wave = np.sin(2 * np.pi * 1.0 * t)
            pulse = rgb_to_bvp(np.vstack([wave, wave, wave]) + 100.0, fps, "GREEN",
                               band=(0.05, 8.0), **options)
            middle = slice(len(t) // 3, 2 * len(t) // 3)
            return pulse[middle].std() / wave[middle].std()

        assert DETREND_CUTOFF == 0.3
        for fps, seconds in ((30.0, 60.0), (30.0, 10.0), (60.0, 10.0)):
            assert gain(fps, seconds) > 0.97               # 60 bpm is kept by the default
            assert gain(fps, seconds) == gain(fps, seconds, detrend_cutoff=DETREND_CUTOFF)
        # detrend_cutoff=None selects the rule of detrend_lambda, whose smoothing parameter
        # is N / 10: the cutoff then follows the length and the frame rate.
        assert gain(30.0, 60.0, detrend_cutoff=None) > 0.95
        assert gain(30.0, 10.0, detrend_cutoff=None) == pytest.approx(0.63, abs=0.03)
        assert gain(60.0, 10.0, detrend_cutoff=None) == pytest.approx(0.30, abs=0.03)

    def test_window_scope_keeps_a_slow_pulse(self):
        # A pulse of 48 bpm with a second harmonic of 45 % of its amplitude. With the
        # default detrending the two scopes agree. With the rule of the length a window of
        # 10 s keeps 41 % of the fundamental, so the harmonic wins.
        fps, t = 30.0, np.arange(1800) / 30.0
        pulse = np.sin(2 * np.pi * 0.8 * t) + 0.45 * np.sin(2 * np.pi * 1.6 * t + 1.0)
        rgb = np.vstack([pulse, pulse, pulse]) * 0.5 + 100.0
        recording, _ = rgb_to_hr(rgb, fps, "GREEN")
        window, _ = rgb_to_hr(rgb, fps, "GREEN", scope="window")
        assert np.median(recording) == pytest.approx(48.0, abs=1.0)
        assert np.median(window) == pytest.approx(48.0, abs=1.0)
        np.testing.assert_allclose(window, recording, atol=1.0)
        length_rule, _ = rgb_to_hr(rgb, fps, "GREEN", scope="window", detrend_cutoff=None)
        assert np.median(length_rule) == pytest.approx(96.0, abs=1.0)
        whole, _ = rgb_to_hr(rgb, fps, "GREEN", detrend_cutoff=None)
        assert np.median(whole) == pytest.approx(48.0, abs=1.0)

    def test_window_scope_bridges_gaps_from_the_whole_trace(self):
        rgb, _ = synth_rgb(seconds=30.0)
        holed = rgb.copy()
        holed[:, 300:306] = np.nan                         # the second window starts without a face
        hr, _ = rgb_to_hr(holed, 30.0, "POS", scope="window")
        assert np.isfinite(hr).all() and np.median(hr) == pytest.approx(72.0, abs=1.5)

    def test_short_trace_is_one_window(self):
        rgb, _ = synth_rgb(seconds=6.0)
        hr, times = rgb_to_hr(rgb, 30.0, "POS", scope="window")
        assert hr.shape == (1,) and times[0] == pytest.approx(3.0)

    def test_window_scope_with_lobes_and_filtering(self):
        rgb, _ = synth_rgb(seconds=30.0)
        hr, _ = rgb_to_hr(rgb, 30.0, "POS", scope="window", selection="lobes")
        assert np.median(hr) == pytest.approx(72.0, abs=1.5)
        hr, _ = rgb_to_hr(rgb, 30.0, "GREEN", scope="window", filtering="pre")
        assert len(hr) == 21

    def test_rejects_bad_input(self):
        rgb, _ = synth_rgb()
        with pytest.raises(ValueError, match="scope"):
            rgb_to_hr(rgb, 30.0, "POS", scope="chunk")
        with pytest.raises(ValueError, match="selection"):
            rgb_to_hr(rgb, 30.0, "POS", scope="window", selection="best")
        with pytest.raises(ValueError, match="shape"):
            rgb_to_hr(rgb.T, 30.0, "POS", scope="window")
        with pytest.raises(ValueError, match="filtering='pre'"):
            rgb_to_hr(rgb, 30.0, "POS", scope="window", filtering="pre")
        for cutoff in (0.0, -1.0, 15.0):
            with pytest.raises(ValueError, match="detrend_cutoff"):
                rgb_to_hr(rgb, 30.0, "POS", detrend_cutoff=cutoff)


def test_tarvainen_detrend_equals_the_dense_form():
    rng = np.random.default_rng(0)
    signal = np.cumsum(rng.normal(size=300)) + 100.0
    n, lam = signal.size, signal.size / 10
    second_difference = scipy.sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)).toarray()
    identity = np.identity(n)
    dense = (identity - np.linalg.inv(identity + lam ** 2 * second_difference.T @ second_difference)) @ signal
    np.testing.assert_allclose(detrend_advanced(signal, 10, "Tarvainen"), dense, atol=1e-8)


# ----------------------------------------------------------------- normalization
def _mesh_from_points(points68):
    """A 478-point mesh that holds the given 68 points at their mesh indices."""
    mesh = np.tile(points68.mean(axis=0), (478, 1))
    mesh[list(_FACEMESH_TO_68)] = points68
    return mesh


class TestLandmarks:
    def test_mesh_reduces_to_68_points(self):
        mesh = np.arange(478 * 2, dtype=float).reshape(478, 2)
        points = landmarks68_from_mesh(mesh)
        assert points.shape == (68, 2)
        np.testing.assert_array_equal(points[30], mesh[4])        # nose tip
        assert len(set(_FACEMESH_TO_68)) == 68
        with pytest.raises(ValueError, match="face mesh"):
            landmarks68_from_mesh(np.zeros((68, 2)))

    def test_extension_adds_cheeks_and_forehead(self):
        canonical = FaceNormalizer().canonical[:68]
        points = extend_landmarks(canonical)
        assert points.shape == (85, 2)
        np.testing.assert_array_equal(points[:68], canonical)
        np.testing.assert_allclose(points[68], (canonical[36] + canonical[31]) / 2)
        # Every forehead point lies above the brow point it is built from.
        assert (points[74:85, 1] < canonical[17:27, 1].min()).all()
        with pytest.raises(ValueError, match=r"\(68, 2\)"):
            extend_landmarks(np.zeros((85, 2)))

    def test_canonical_variant_moves_only_the_outer_cheek_points(self):
        canonical = FaceNormalizer().canonical[:68]
        changed = np.any(extend_landmarks(canonical) != extend_landmarks(canonical, canonical=True), axis=1)
        assert set(np.flatnonzero(changed)) == {70, 73}


class TestFaceNormalizer:
    def test_mesh_uses_all_85_points_and_distinct_triangles(self):
        assert {i for triangle in _TRIANGLES for i in triangle} == set(range(85))
        assert len(set(_TRIANGLES)) == len(_TRIANGLES) == 126

    def test_size_and_coverage(self):
        normalizer = FaceNormalizer()
        assert (normalizer.height, normalizer.width) == (240, 218)
        assert normalizer.mask.shape == (240, 218)
        assert 0.6 < normalizer.mask.mean() < 0.8
        # Eyes and the inside of the mouth stay outside the mesh.
        for points in (range(36, 42), range(42, 48), range(60, 68)):
            x, y = normalizer.canonical[list(points)].mean(axis=0).astype(int)
            assert not normalizer.mask[y, x]
        with pytest.raises(ValueError, match="at least 48"):
            FaceNormalizer(height=20)

    def test_warp_of_a_scaled_face_samples_the_right_pixels(self):
        # A frame whose color is a linear ramp: bilinear sampling is exact on it, so the
        # normalized face must show the ramp value of the place each pixel comes from.
        normalizer = FaceNormalizer(height=120)
        yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
        frame = np.dstack([0.2 * xx + 10, 0.2 * yy + 20, 0.1 * (xx + yy) + 30])
        scale, offset = 2.0, np.array([60.0, 40.0])
        landmarks = normalizer.canonical * scale + offset        # 85 points
        face = normalizer(frame, landmarks)
        assert face.shape == (120, normalizer.width, 3)
        rows, cols = np.nonzero(normalizer.mask)
        expected = np.column_stack([0.2 * (cols * scale + offset[0]) + 10,
                                    0.2 * (rows * scale + offset[1]) + 20,
                                    0.1 * (cols * scale + offset[0] + rows * scale + offset[1]) + 30])
        np.testing.assert_allclose(face[rows, cols], expected, atol=0.05)
        assert not face[~normalizer.mask].any()

    def test_accepts_68_points_and_a_mesh(self):
        normalizer = FaceNormalizer(height=96)
        points68 = normalizer.canonical[:68] * 2 + 30
        frame = np.full((300, 300, 3), 120, np.uint8)
        from_68 = normalizer(frame, points68)
        from_mesh = normalizer(frame, _mesh_from_points(points68))
        np.testing.assert_array_equal(from_68, from_mesh)
        assert from_68.dtype == np.uint8 and (from_68[normalizer.mask] == 120).all()
        with pytest.raises(ValueError, match="68, 85, 468 or 478"):
            normalizer(frame, np.zeros((5, 2)))


class TestFaceColorMeans:
    def test_whole_face_halves_and_grid(self):
        face = np.zeros((40, 40, 3), np.uint8)
        face[:, :20] = (10, 20, 30)          # BGR, left half of the image
        face[:, 20:] = (40, 50, 60)
        means = face_color_means(face, grid=2)
        np.testing.assert_allclose(means["right"], (30, 20, 10))     # side of the person
        np.testing.assert_allclose(means["left"], (60, 50, 40))
        np.testing.assert_allclose(means["face"], (45, 35, 25))
        assert means["grid"].shape == (4, 3)
        np.testing.assert_allclose(means["grid"][0], (30, 20, 10))
        np.testing.assert_allclose(face_color_means(face[..., ::-1], order="rgb")["face"], (45, 35, 25))

    def test_black_pixels_are_left_out(self):
        face = np.zeros((40, 40, 3), np.uint8)
        face[:10] = (100, 100, 100)
        means = face_color_means(face, grid=2)
        np.testing.assert_allclose(means["face"], (100, 100, 100))
        assert np.isnan(means["grid"][2:]).all()
        assert np.isnan(face_color_means(np.zeros((8, 8, 3), np.uint8))["face"]).all()
        with pytest.raises(ValueError, match="order"):
            face_color_means(face, order="hsv")


# ------------------------------------------------------------------------ pipeline
class _FakeStages:
    """Detector and landmark stage that place a fixed face and count their calls."""

    def __init__(self, points68, lose=()):
        self.mesh = _mesh_from_points(points68)
        self.lose = set(lose)
        self.frame = -1
        self.detector_calls = 0

    def detector(self, frame):
        self.detector_calls += 1
        found = self.frame not in self.lose
        low, high = self.mesh.min(axis=0), self.mesh.max(axis=0)
        return SimpleNamespace(boxes=np.array([[*low, *high]]) if found else np.zeros((0, 4)))

    def landmarks(self, frame, boxes):
        found = self.frame not in self.lose
        keypoints = SimpleNamespace(xy=self.mesh) if found else None
        return [SimpleNamespace(keypoints=keypoints)]


def _pulsing_frames(count, fps, hr_bpm, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([110.0, 130.0, 180.0])                     # BGR skin tone
    gain = np.array([0.6, 2.0, 1.0])
    for index in range(count):
        pulse = np.sin(2 * np.pi * hr_bpm / 60.0 * index / fps)
        frame = base + gain * pulse + rng.normal(0, 2.0, (200, 200, 3))
        yield np.clip(np.rint(frame), 0, 255).astype(np.uint8)


class TestFace2PPG:
    def _pipeline(self, stages, **kwargs):
        return Face2PPG(detector=stages.detector, landmarks=stages.landmarks, height=96, **kwargs)

    def test_heart_rate_from_frames(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        pipeline = self._pipeline(stages, grid=3)
        for stages.frame, frame in enumerate(_pulsing_frames(450, 30.0, 72.0)):
            pipeline.push(frame)
        result = pipeline.result(30.0)
        assert result.rgb.shape == (3, 450) and result.valid.all()
        assert result.rgb[0].mean() > result.rgb[1].mean() > result.rgb[2].mean()   # R > G > B
        assert result.grid.shape == (9, 3, 450)
        assert result.sides["left"].shape == (3, 450)
        assert np.median(result.hr) == pytest.approx(72.0, abs=1.5)
        assert result.mean_hr == pytest.approx(72.0, abs=1.5)
        assert result.method == "POS"
        assert stages.detector_calls == 1          # detected once, then followed

    def test_window_scope(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        pipeline = self._pipeline(stages, method="OMIT", scope="window")
        for stages.frame, frame in enumerate(_pulsing_frames(450, 30.0, 72.0)):
            pipeline.push(frame)
        result = pipeline.result(30.0)
        expected, _ = rgb_to_hr(result.rgb, 30.0, "OMIT", scope="window")
        np.testing.assert_array_equal(result.hr, expected)
        np.testing.assert_array_equal(result.bvp, rgb_to_bvp(result.rgb, 30.0, "OMIT"))
        assert np.median(result.hr) == pytest.approx(72.0, abs=1.5)
        with pytest.raises(ValueError, match="scope"):
            self._pipeline(stages, scope="chunk")

    @pytest.mark.parametrize("cutoff", [None, 0.5])
    def test_detrend_cutoff(self, cutoff):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        assert self._pipeline(stages).detrend_cutoff == DETREND_CUTOFF
        pipeline = self._pipeline(stages, scope="window", detrend_cutoff=cutoff)
        assert pipeline.detrend_cutoff == cutoff
        for stages.frame, frame in enumerate(_pulsing_frames(450, 30.0, 72.0)):
            pipeline.push(frame)
        result = pipeline.result(30.0)
        expected, _ = rgb_to_hr(result.rgb, 30.0, "POS", scope="window", detrend_cutoff=cutoff)
        np.testing.assert_array_equal(result.hr, expected)
        np.testing.assert_array_equal(result.bvp,
                                      rgb_to_bvp(result.rgb, 30.0, "POS", detrend_cutoff=cutoff))
        assert not np.array_equal(result.bvp, rgb_to_bvp(result.rgb, 30.0, "POS"))
        assert np.median(result.hr) == pytest.approx(72.0, abs=1.5)
        with pytest.raises(ValueError, match="detrend_cutoff"):
            self._pipeline(stages, detrend_cutoff=0.0)

    def test_lost_face_is_detected_again_and_bridged(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20, lose=range(100, 104))
        pipeline = self._pipeline(stages)
        for stages.frame, frame in enumerate(_pulsing_frames(450, 30.0, 72.0)):
            sample = pipeline.push(frame)
            assert (sample is None) == (stages.frame in stages.lose)
        result = pipeline.result(30.0)
        assert list(np.flatnonzero(~result.valid)) == [100, 101, 102, 103]
        assert np.isnan(result.rgb[:, 100:104]).all()
        assert np.isfinite(result.bvp).all()
        assert np.median(result.hr) == pytest.approx(72.0, abs=1.5)
        assert stages.detector_calls == 1 + 4      # the first frame and each lost frame

    def test_frame_times_correct_an_uneven_capture(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        pipeline = self._pipeline(stages)
        keep = np.ones(600, bool)
        keep[::7] = False                           # one frame in seven is dropped
        times = np.arange(600)[keep] / 30.0
        frames = (f for f, kept in zip(_pulsing_frames(600, 30.0, 72.0), keep) if kept)
        for stages.frame, frame in enumerate(frames):
            pipeline.push(frame)
        assert np.median(pipeline.result(30.0, times=times).hr) == pytest.approx(72.0, abs=1.5)
        # Without the times the frames are taken as evenly spaced and the rate is wrong.
        assert abs(np.median(pipeline.result(30.0).hr) - 72.0) > 5.0

    def test_run_needs_a_frame_rate_and_a_face(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20, lose=range(1000))
        pipeline = self._pipeline(stages)
        with pytest.raises(ValueError, match="frame rate"):
            pipeline.run(_pulsing_frames(5, 30.0, 72.0))
        with pytest.raises(ValueError, match="no face"):
            stages.frame = 0
            pipeline.run(list(_pulsing_frames(5, 30.0, 72.0)), fps=30.0)
        with pytest.raises(ValueError, match="no frame"):
            self._pipeline(stages).result(30.0)
        with pytest.raises(ValueError, match="Unknown rPPG method"):
            Face2PPG("PCA", detector=stages.detector, landmarks=stages.landmarks)


class TestLobeSelection:
    """Heart rate among the strongest lobes of the spectrum, with the previous estimates."""

    def test_lobes_are_ordered_by_power(self):
        # Three smooth lobes at bins 20, 60 and 100 with heights 1, 3 and 2.
        bins = np.arange(128)
        power = sum(height * np.exp(-0.5 * ((bins - center) / 4.0) ** 2)
                    for center, height in ((20, 1.0), (60, 3.0), (100, 2.0)))
        lobes = spectral_lobes(power)
        assert len(lobes) == 3
        assert np.allclose(lobes, [60, 100, 20], atol=1)

    def test_a_falling_spectrum_has_no_lobe(self):
        assert spectral_lobes(np.array([5.0, 4.0, 3.0, 2.0])) == []
        assert spectral_lobes(np.array([1.0])) == []

    def test_first_window_averages_the_lobes_of_similar_power(self):
        # No history: lobes within one third of the strongest are averaged.
        assert select_lobe([], [70.0, 74.0, 120.0], [1.0, 0.8, 0.3]) == pytest.approx(72.0)
        assert select_lobe([], [70.0, 140.0], [1.0, 0.5]) == pytest.approx(70.0)

    def test_a_lobe_near_the_history_is_accepted(self):
        assert select_lobe([72.0, 72.0, 72.0], [73.0], [1.0]) == pytest.approx(73.0)

    def test_a_far_lobe_moves_the_estimate_only_partly(self):
        # One strong lobe at 130 bpm after a history at 72 bpm: the estimate moves toward
        # it and stays far below it.
        estimate = select_lobe([72.0, 72.0, 72.0], [130.0], [1.0])
        assert 72.0 < estimate < 95.0

    def test_the_order_of_the_lobes_does_not_matter(self):
        first = select_lobe([72.0, 71.0], [73.0, 140.0], [1.0, 0.9])
        second = select_lobe([72.0, 71.0], [140.0, 73.0], [0.9, 1.0])
        assert first == pytest.approx(second)

    def test_a_weak_second_lobe_is_ignored(self):
        # A lobe below four fifths of the strongest lobe is not a candidate.
        assert select_lobe([72.0], [73.0, 140.0], [1.0, 0.7]) == pytest.approx(select_lobe([72.0], [73.0], [1.0]))

    def test_bad_input_raises(self):
        with pytest.raises(ValueError):
            select_lobe([72.0], [], [])
        with pytest.raises(ValueError):
            select_lobe([72.0], [70.0, 80.0], [1.0])

    def test_selection_in_bvp_to_hr_holds_a_steady_heart_rate(self):
        rgb, _ = synth_rgb(hr_bpm=72.0, fps=30.0, seconds=30.0)
        bvp = rgb_to_bvp(rgb, 30.0, "POS")
        peak, times = bvp_to_hr(bvp, 30.0)
        lobes, times_lobes = bvp_to_hr(bvp, 30.0, selection="lobes")
        assert len(lobes) == len(peak) and np.allclose(times, times_lobes)
        assert np.allclose(lobes, 72.0, atol=3.0)

    def test_selection_smooths_a_window_with_a_wrong_peak(self):
        # 72 bpm, with 10 s in the middle where a 130 bpm component is the stronger one.
        fps, seconds = 30.0, 40.0
        t = np.arange(int(fps * seconds)) / fps
        burst = ((t > 15) & (t < 25)) * 1.6 * np.sin(2 * np.pi * 130 / 60 * t)
        bvp = np.sin(2 * np.pi * 72 / 60 * t) + burst
        peak, _ = bvp_to_hr(bvp, fps)
        lobes, _ = bvp_to_hr(bvp, fps, selection="lobes")
        assert peak.max() > 120.0                       # the plain peak jumps to the burst
        assert np.abs(lobes - 72.0).mean() < np.abs(peak - 72.0).mean()

    def test_unknown_selection_raises(self):
        with pytest.raises(ValueError, match="selection"):
            bvp_to_hr(np.zeros(300), 30.0, selection="median")
        with pytest.raises(ValueError, match="selection"):
            Face2PPG(selection="median", detector=object(), landmarks=object())

    def test_flat_signal_does_not_fail(self):
        hr, _ = bvp_to_hr(np.zeros(600), 30.0, selection="lobes")
        assert len(hr) > 0 and np.isfinite(hr).all()


class TestFaceOvalCrop:
    """Input of a trained network: the face oval on black, resized to a square."""

    def _mesh(self, center=(100.0, 90.0), radii=(40.0, 60.0)):
        from pysen2sem.signals.ppg.deep import FACE_OVAL
        mesh = np.tile(np.array(center), (478, 1))
        angles = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
        mesh[list(FACE_OVAL)] = np.array(center) + np.c_[radii[0] * np.sin(angles), -radii[1] * np.cos(angles)]
        return mesh

    def test_crop_is_rgb_on_black(self):
        frame = np.zeros((200, 220, 3), np.uint8)
        frame[:] = (255, 128, 0)                                # BGR: blue 255, green 128
        crop = face_oval_crop(frame, self._mesh())
        assert crop.shape == (72, 72, 3) and crop.dtype == np.uint8
        assert tuple(crop[36, 36]) == (0, 128, 255)             # RGB inside the oval
        assert not crop[0, 0].any() and not crop[-1, -1].any()  # corners lie outside the oval

    def test_box_is_stretched_to_the_square(self):
        # The oval is 80 x 120 pixels. It touches the four sides of the square crop.
        frame = np.full((200, 220, 3), 200, np.uint8)
        crop = face_oval_crop(frame, self._mesh(), size=64)
        filled = crop.any(axis=2)
        assert filled[32].mean() > 0.9 and filled[:, 32].mean() > 0.9

    def test_oval_outside_the_frame_gives_black(self):
        frame = np.full((100, 100, 3), 200, np.uint8)
        crop = face_oval_crop(frame, self._mesh(center=(400.0, 400.0)), size=32)
        assert crop.shape == (32, 32, 3) and not crop.any()


class TestContrastPhys:
    """Runner of the Contrast-Phys network, with random weights."""

    @pytest.fixture(scope="class")
    def weights(self, tmp_path_factory):
        torch = pytest.importorskip("torch")
        from pysen2sem.modules.ContrastPhys import ContrastPhysNet
        torch.manual_seed(0)
        path = tmp_path_factory.mktemp("contrastphys") / "random.pt"
        torch.save(ContrastPhysNet().state_dict(), path)
        return path

    def test_parameter_names_match_the_original_code(self):
        pytest.importorskip("torch")
        from pysen2sem.modules.ContrastPhys import ContrastPhysNet
        state = ContrastPhysNet().state_dict()
        assert len(state) == 79
        assert state["start.0.weight"].shape == (32, 3, 1, 5, 5)
        assert state["end.1.weight"].shape == (1, 64, 1, 1, 1)

    def test_network_output_has_the_grid_and_its_mean(self):
        torch = pytest.importorskip("torch")
        from pysen2sem.modules.ContrastPhys import ContrastPhysNet
        network = ContrastPhysNet().eval()
        with torch.no_grad():
            out = network(torch.rand(2, 3, 18, 36, 36) * 255)   # 18 frames: odd length after pooling
        assert out.shape == (2, 5, 18)
        assert torch.allclose(out[:, -1], out[:, :4].mean(dim=1), atol=1e-5)

    def test_one_sample_for_each_frame(self, weights):
        from pysen2sem.signals import ContrastPhys
        model = ContrastPhys(weights, chunk=16, batch_size=2)
        crops = np.random.default_rng(0).integers(0, 255, (40, 36, 36, 3), dtype=np.uint8)
        pulse = model.predict(crops)
        assert pulse.shape == (40,) and np.isfinite(pulse).all()
        # Two full chunks, then the last 8 samples of a chunk aligned to the end.
        assert np.allclose(pulse[:16], model.predict(crops[:16]), atol=1e-4)
        assert np.allclose(pulse[32:], model.predict(crops[24:])[-8:], atol=1e-4)
        assert np.allclose(pulse, ContrastPhys(weights, chunk=16, batch_size=1).predict(crops), atol=1e-4)

    def test_filtered_output(self, weights):
        from pysen2sem.signals import ContrastPhys
        model = ContrastPhys(weights, chunk=64)
        crops = np.random.default_rng(1).integers(0, 255, (96, 36, 36, 3), dtype=np.uint8)
        bvp = model.predict(crops, fps=30.0)
        assert bvp.shape == (96,) and np.isfinite(bvp).all()
        assert abs(bvp.mean()) < abs(model.predict(crops).mean()) + 1e-6

    def test_bad_input_raises(self, weights):
        from pysen2sem.signals import ContrastPhys
        model = ContrastPhys(weights, chunk=16)
        with pytest.raises(ValueError, match="at least 16 frames"):
            model.predict(np.zeros((10, 36, 36, 3), np.uint8))
        with pytest.raises(ValueError, match="shape"):
            model.predict(np.zeros((40, 36, 36), np.uint8))
        with pytest.raises(ValueError, match="chunk"):
            ContrastPhys(weights, chunk=4)

    def test_weights_of_another_network_are_refused(self, tmp_path):
        torch = pytest.importorskip("torch")
        from pysen2sem.signals import ContrastPhys
        path = tmp_path / "other.pt"
        torch.save({"layer.weight": torch.zeros(2, 2)}, path)
        with pytest.raises(RuntimeError):
            ContrastPhys(path)


class TestFace2PPGCrops:
    def test_crops_are_stored_for_each_frame(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20, lose={0, 5})
        pipeline = Face2PPG(detector=stages.detector, landmarks=stages.landmarks, height=96, crops=48)
        for stages.frame, frame in enumerate(_pulsing_frames(330, 30.0, 72.0)):
            pipeline.push(frame)
        result = pipeline.result(30.0)
        assert result.crops.shape == (330, 48, 48, 3) and result.crops.dtype == np.uint8
        assert not result.crops[0].any()                          # no face yet: black
        assert np.array_equal(result.crops[5], result.crops[4])   # lost face: previous crop
        assert result.crops[10].any()

    def test_crops_follow_the_even_time_grid(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        pipeline = Face2PPG(detector=stages.detector, landmarks=stages.landmarks, height=96, crops=32)
        frames = list(_pulsing_frames(330, 30.0, 72.0))
        times = np.delete(np.arange(340) / 30.0, np.arange(100, 110))        # ten dropped frames
        for stages.frame, frame in enumerate(frames):
            pipeline.push(frame)
        result = pipeline.result(30.0, times=times)
        assert len(result.crops) == result.rgb.shape[1] == len(result.valid)

    def test_no_crops_by_default(self):
        stages = _FakeStages(FaceNormalizer(height=96).canonical[:68] * 1.5 + 20)
        pipeline = Face2PPG(detector=stages.detector, landmarks=stages.landmarks, height=96)
        for stages.frame, frame in enumerate(_pulsing_frames(330, 30.0, 72.0)):
            pipeline.push(frame)
        assert pipeline.result(30.0).crops is None

