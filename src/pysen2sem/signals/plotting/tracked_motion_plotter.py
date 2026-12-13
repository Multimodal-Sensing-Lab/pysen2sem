"""Temporal overlay for camera-compensated tracked-object motion."""

from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ...core.overlay import OverlayCanvas, SS, alpha_composite
from ...core.panel import PanelMixin
from ..motion.camera import CameraMotionFrame


class TrackedMotionPlotter(PanelMixin):
    """Overlay recent camera-compensated X/Y trajectories for tracked objects.

    The panel plots either per-frame or cumulative residual face/box-centre displacement:
    X as a percentage of frame width and Y as a percentage of frame height. This
    normalization is more comparable across resolutions than raw pixels. Positive X is
    right and positive Y is down. If ``track_ids`` is omitted, the first ``max_tracks``
    IDs observed are selected and held stable for the run.

    Args:
        track_ids (iterable[int], optional): Explicit IDs to plot.
        max_tracks (int): Maximum automatically selected IDs.
        window_size (int): Recent processed frames retained per track.
        fps (float): Processing frame rate, used for the initial time-window width.
        signal (str): ``"cumulative"`` for an adjusted trajectory or ``"delta"`` for
            inter-frame adjusted motion. Defaults to ``"cumulative"``.
        canvas_width (int): Rendered panel width in pixels.
        canvas_height (int): Rendered panel height in pixels.
    """

    PANEL_POSITION = "bottom_right"
    PANEL_MARGIN = 10
    PANEL_BACKDROP = True
    PANEL_BACKDROP_PAD = 5
    PANEL_BACKDROP_ALPHA = 0.15

    def __init__(
        self,
        track_ids: Optional[Iterable[int]] = None,
        *,
        max_tracks: int = 3,
        window_size: int = 300,
        fps: float = 30.0,
        signal: str = "cumulative",
        canvas_width: int = 500,
        canvas_height: int = 240,
    ):
        if max_tracks < 1 or window_size < 2:
            raise ValueError("max_tracks must be >= 1 and window_size must be >= 2")
        if signal not in ("cumulative", "delta"):
            raise ValueError("signal must be 'cumulative' or 'delta'")
        self.max_tracks = int(max_tracks)
        self.window_size = int(window_size)
        self.fps = float(fps) if fps > 0 else 30.0
        self.signal = signal
        self.canvas_width = int(canvas_width)
        self.canvas_height = int(canvas_height)
        self.selected_track_ids = [] if track_ids is None else list(dict.fromkeys(
            int(track_id) for track_id in track_ids
        ))
        self._automatic_selection = track_ids is None
        self._buffers: dict[int, tuple[deque, deque, deque]] = {}
        self._latest_camera_text = "Camera: collecting background flow"
        self._fig = None
        self._axes = None
        self._camera_label = None
        self._lines: dict[int, tuple[Line2D, Line2D]] = {}
        self._legend_track_count = 0

    def _buffer(self, track_id: int) -> tuple[deque, deque, deque]:
        if track_id not in self._buffers:
            self._buffers[track_id] = (
                deque(maxlen=self.window_size),
                deque(maxlen=self.window_size),
                deque(maxlen=self.window_size),
            )
        return self._buffers[track_id]

    def update(self, motion: CameraMotionFrame) -> None:
        """Append one frame of motion signals to the plotted histories."""
        by_id = {track.track_id: track for track in motion.tracks}
        if self._automatic_selection:
            # Trackers do not promise output order (some emit newest/highest IDs
            # first). Choose numerically lowest IDs deterministically: these were
            # established earliest and are usually the longest-lived trajectories.
            for track_id in sorted(by_id):
                if (track_id not in self.selected_track_ids
                        and len(self.selected_track_ids) < self.max_tracks):
                    self.selected_track_ids.append(track_id)

        camera = motion.camera
        methods = {
            track.compensation_method
            for track_id, track in by_id.items()
            if track_id in self.selected_track_ids
        }
        method_text = " / ".join(sorted(methods)) if methods else "affine"
        method_text = (
            method_text
            .replace("affine+", "")
            .replace("aligned_parallax", "parallax")
            .replace("deadband", "noise gate")
        )
        if camera.valid:
            self._latest_camera_text = (
                f"Background Δ ({camera.dx:+.1f}, {camera.dy:+.1f}) px · "
                f"signal {method_text}"
            )
        else:
            self._latest_camera_text = f"Camera estimate: {camera.status}"

        for track_id in self.selected_track_ids:
            times, xs, ys = self._buffer(track_id)
            times.append(float(motion.timestamp))
            track = by_id.get(track_id)
            if track is None:
                xs.append(np.nan)
                ys.append(np.nan)
            else:
                if self.signal == "delta":
                    residual = track.residual_delta_normalized
                    if residual is None:
                        xs.append(np.nan)
                        ys.append(np.nan)
                        continue
                    x, y = residual
                else:
                    x, y = track.cumulative_residual_normalized
                xs.append(100.0 * x)
                ys.append(100.0 * y)

    def panel_visible(self) -> bool:
        """Hide the panel until at least one track has been selected."""
        return bool(self.selected_track_ids)

    def _setup_figure(self) -> None:
        self._fig, self._axes = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(self.canvas_width / 80, self.canvas_height / 80),
            dpi=80 * SS,
        )
        title = (
            "Adjusted per-frame tracked motion"
            if self.signal == "delta"
            else "Adjusted tracked-object trajectory"
        )
        self._fig.suptitle(
            title,
            fontsize=9,
            fontweight="bold",
            y=0.985,
        )
        self._camera_label = self._fig.text(
            0.5,
            0.885,
            self._latest_camera_text,
            ha="center",
            va="center",
            fontsize=6.5,
        )
        if self.signal == "delta":
            labels = ("ΔX (% width/frame)", "ΔY (% height/frame)")
        else:
            labels = ("X (% width, +right)", "Y (% height, +down)")
        for axis, label in zip(self._axes, labels):
            axis.set_ylabel(label, fontsize=6.5)
            axis.grid(True, alpha=0.25, linestyle="--", linewidth=0.45)
            axis.axhline(0.0, color="#777777", linewidth=0.55, alpha=0.65)
            axis.tick_params(labelsize=6.5)
        self._axes[-1].set_xlabel("Time (s)", fontsize=7)
        self._fig.subplots_adjust(left=0.14, right=0.98, top=0.83, bottom=0.17, hspace=0.14)

    def _ensure_lines(self) -> None:
        if self._fig is None:
            self._setup_figure()
        palette = plt.get_cmap("tab10")
        for index, track_id in enumerate(self.selected_track_ids):
            if track_id in self._lines:
                continue
            color = palette(index % 10)
            x_line, = self._axes[0].plot(
                [], [], color=color, linewidth=1.25, label=f"ID {track_id}"
            )
            y_line, = self._axes[1].plot([], [], color=color, linewidth=1.25)
            self._lines[track_id] = x_line, y_line
        if self._lines and len(self._lines) != self._legend_track_count:
            self._axes[0].legend(
                loc="upper left", fontsize=6.2, frameon=False, ncol=min(3, len(self._lines))
            )
            self._legend_track_count = len(self._lines)

    @staticmethod
    def _limits(values: list[np.ndarray]) -> tuple[float, float]:
        finite = [array[np.isfinite(array)] for array in values if np.isfinite(array).any()]
        if not finite:
            return -1.0, 1.0
        combined = np.concatenate(finite)
        low, high = float(combined.min()), float(combined.max())
        margin = max(0.25, 0.12 * (high - low))
        if low == high:
            margin = max(margin, abs(low) * 0.1)
        return low - margin, high + margin

    def render(self) -> Optional[np.ndarray]:
        """Render the current two-axis trajectory panel as a BGR image."""
        if not self.selected_track_ids:
            return None
        sample_count = max((len(self._buffer(i)[0]) for i in self.selected_track_ids), default=0)
        if sample_count < 2:
            return self._empty_canvas()

        self._ensure_lines()
        x_values, y_values, all_times = [], [], []
        for track_id in self.selected_track_ids:
            times, xs, ys = self._buffer(track_id)
            time_array = np.asarray(times, dtype=float)
            x_array = np.asarray(xs, dtype=float)
            y_array = np.asarray(ys, dtype=float)
            self._lines[track_id][0].set_data(time_array, x_array)
            self._lines[track_id][1].set_data(time_array, y_array)
            x_values.append(x_array)
            y_values.append(y_array)
            if len(time_array):
                all_times.append(time_array)

        if all_times:
            latest = max(float(time_values[-1]) for time_values in all_times)
            earliest = min(float(time_values[0]) for time_values in all_times)
            window = self.window_size / self.fps
            left = max(earliest, latest - window)
            if latest <= left:
                latest = left + 1.0 / self.fps
            self._axes[-1].set_xlim(left, latest)
        self._axes[0].set_ylim(*self._limits(x_values))
        self._axes[1].set_ylim(*self._limits(y_values))
        self._camera_label.set_text(self._latest_camera_text)

        self._fig.canvas.draw()
        try:
            buffer = np.frombuffer(self._fig.canvas.buffer_rgba(), dtype=np.uint8)
            buffer = buffer.reshape(self._fig.canvas.get_width_height()[::-1] + (4,))
            canvas = cv2.cvtColor(buffer, cv2.COLOR_RGBA2BGR)
        except AttributeError:
            buffer = np.frombuffer(self._fig.canvas.tostring_rgb(), dtype=np.uint8)
            buffer = buffer.reshape(self._fig.canvas.get_width_height()[::-1] + (3,))
            canvas = cv2.cvtColor(buffer, cv2.COLOR_RGB2BGR)
        if canvas.shape[:2] != (self.canvas_height, self.canvas_width):
            canvas = cv2.resize(
                canvas,
                (self.canvas_width, self.canvas_height),
                interpolation=cv2.INTER_AREA,
            )
        return canvas

    def _empty_canvas(self) -> np.ndarray:
        canvas = np.full(
            (self.canvas_height, self.canvas_width, 3), 245, dtype=np.uint8
        )
        overlay = OverlayCanvas(self.canvas_width, self.canvas_height)
        message = "Collecting camera-compensated motion..."
        width, height = overlay.measure(message, 20, bold=True)
        overlay.text(
            ((self.canvas_width - width) / 2, (self.canvas_height - height) / 2),
            message,
            size=20,
            color=(90, 90, 90),
            bold=True,
        )
        alpha_composite(canvas, overlay.render(), 0, 0)
        return canvas

    def clear(self) -> None:
        """Clear signal history and release the cached Matplotlib figure."""
        self._buffers.clear()
        if self._automatic_selection:
            self.selected_track_ids.clear()
        if self._fig is not None:
            plt.close(self._fig)
        self._fig = None
        self._axes = None
        self._camera_label = None
        self._lines.clear()
        self._legend_track_count = 0
