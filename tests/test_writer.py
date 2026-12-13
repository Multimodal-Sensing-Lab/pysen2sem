"""Video-writer selection without depending on codecs installed on the test host."""

import pytest

import pysen2sem.capture.writer as writer_module


def _fourcc(name):
    """OpenCV's little-endian integer FourCC representation."""
    return sum(ord(character) << (8 * index) for index, character in enumerate(name))


class _FakeWriter:
    def __init__(self, opened):
        self._opened = opened
        self.released = False

    # OpenCV deliberately uses this camel-case method name.
    # noinspection PyPep8Naming
    def isOpened(self):
        return self._opened

    def release(self):
        self.released = True


def test_explicit_mp4v_skips_the_h264_probe(monkeypatch, tmp_path):
    attempts = []

    def fake_writer(path, fourcc, fps, frame_size):
        attempts.append((path, fourcc, fps, frame_size))
        return _FakeWriter(opened=fourcc == _fourcc("mp4v"))

    monkeypatch.setattr(writer_module.cv2, "VideoWriter", fake_writer)
    opened = writer_module.open_video_writer(
        tmp_path / "out.mp4", 24, (1280, 720), codec="mp4v"
    )

    assert opened.isOpened()
    assert [attempt[1] for attempt in attempts] == [_fourcc("mp4v")]


def test_auto_codec_still_falls_back_after_verifying_h264(monkeypatch, tmp_path):
    attempts = []
    def fake_writer(_path, fourcc, _fps, _frame_size):
        attempts.append(fourcc)
        return _FakeWriter(opened=fourcc == _fourcc("mp4v"))

    monkeypatch.setattr(writer_module.cv2, "VideoWriter", fake_writer)
    with pytest.warns(RuntimeWarning, match="wrote 'mp4v'"):
        writer_module.open_video_writer(
            tmp_path / "out.mp4", 24, (1280, 720), codec="auto"
        )

    assert attempts == [_fourcc("avc1"), _fourcc("mp4v")]


@pytest.mark.parametrize("codec", ["h2645", "x", 123])
def test_invalid_codec_is_rejected(codec, tmp_path):
    with pytest.raises(ValueError, match="four-character FourCC"):
        writer_module.open_video_writer(
            tmp_path / "out.mp4", 24, (1280, 720), codec=codec
        )
