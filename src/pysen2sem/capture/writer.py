"""Opening a video writer that actually works.

OpenCV's ``VideoWriter`` does not raise when it cannot find an encoder: it returns an
object whose ``isOpened()`` is ``False``, and every ``write()`` call is silently
discarded. The run finishes "successfully" and leaves behind an unplayable, often
zero-byte file.

That is easy to hit in practice, because many ``opencv-python`` wheels ship without a
usable H.264 encoder. Depending on the backend, FFmpeg may report a missing OpenH264
runtime, an unavailable hardware device, or a codec-initialization failure while the
writer remains closed.

:func:`open_video_writer` can try H.264 first for broad playback support, verifies the
writer really opened, falls back to the commonly available MPEG-4 encoder with a
warning, and raises if neither works — so a missing codec can never be mistaken for a
successful export. Callers can request ``mp4v`` directly to avoid a noisy H.264 backend
probe on systems without an H.264 encoder.
"""

import warnings

import cv2

__all__ = ["open_video_writer"]

#: Encoders tried in order. H.264 first for compatibility, MPEG-4 as the fallback that
#: is commonly compiled into OpenCV builds.
_CODECS = ("avc1", "mp4v")


def open_video_writer(path, fps, frame_size, codec=None):
    """Open a video writer, falling back if the preferred encoder is unavailable.

    Args:
        path (str | os.PathLike): Destination video file.
        fps (float): Frame rate to record in the container. Must be > 0.
        frame_size (tuple[int, int]): ``(width, height)`` in pixels.
        codec (str, optional): Force a single four-character FourCC (e.g. ``"mp4v"``
            or ``"avc1"``) instead of trying H.264 then MPEG-4. ``"auto"`` is an
            alias for ``None``. Defaults to ``None``.

    Returns:
        cv2.VideoWriter: An opened writer. Release it when done.

    Raises:
        ValueError: If ``fps``, ``frame_size`` or ``codec`` is not usable.
        RuntimeError: If no requested encoder could open the file. The message names
            what was tried.

    Warns:
        RuntimeWarning: If H.264 was unavailable and a fallback encoder was used, so the
            output format is not silently different from what was attempted.

    Example:
        ```python
        from pysen2sem.capture import open_video_writer

        writer = open_video_writer("out.mp4", 30.0, (1920, 1080))
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        ```
    """
    width, height = (int(v) for v in frame_size)
    if width <= 0 or height <= 0:
        raise ValueError(f"frame_size must be positive, got {frame_size!r}.")
    fps = float(fps)
    if not fps > 0:
        raise ValueError(f"fps must be positive, got {fps!r}.")

    if codec == "auto":
        codec = None
    if codec is not None and (not isinstance(codec, str) or len(codec) != 4):
        raise ValueError("codec must be a four-character FourCC, 'auto', or None")

    candidates = (codec,) if codec else _CODECS
    for name in candidates:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*name),
                                 fps, (width, height))
        if writer.isOpened():
            if name != candidates[0]:
                warnings.warn(
                    f"The {candidates[0]!r} encoder is unavailable in this OpenCV build; "
                    f"wrote {name!r} instead. For H.264 output, install or configure "
                    f"an H.264 encoder supported by your OpenCV/FFmpeg installation.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return writer
        writer.release()

    raise RuntimeError(
        f"Could not open a video writer for {str(path)!r} at {width}x{height} @ {fps} fps. "
        f"Tried {', '.join(repr(c) for c in candidates)}. None of those encoders is "
        f"available through this OpenCV/FFmpeg build."
    )
