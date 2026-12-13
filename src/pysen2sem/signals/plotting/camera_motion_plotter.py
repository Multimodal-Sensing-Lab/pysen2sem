"""Temporal overlay for global background/camera motion signals."""

from __future__ import annotations

from collections import deque
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ...core.overlay import OverlayCanvas, SS, alpha_composite
from ...core.panel import PanelMixin
from ..motion.camera import CameraMotionFrame


class CameraMotionPlotter(PanelMixin):
    """Overlay recent global image motion and equivalent camera angles.

    The upper axis shows the per-frame background displacement at the image centre in
    pixels. The lower axis shows equivalent yaw/pitch plus camera roll in degrees.
    Yaw and pitch require either focal length or horizontal field of view in the
    associated :class:`~pysen2sem.signals.CameraMotionEstimator`; without that
    calibration, only roll is plotted.

    Equivalent yaw/pitch describe the pure camera rotation that would create the
    observed centre displacement. Monocular image translation and parallax are
    indistinguishable from rotation in this model, so these are visualization signals,
    not recovered 3-D camera pose.

    Args:
        window_size (int): Recent processed frames retained in the plot.
        fps (float): Processing frame rate, used for the initial time-window width.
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
        *,
        window_size: int = 300,
        fps: float = 30.0,
        canvas_width: int = 500,
        canvas_height: int = 240,
    ):
        if window_size < 2:
            raise ValueError("window_size must be >= 2")
        self.window_size = int(window_size)
        self.fps = float(fps) if fps > 0 else 30.0
        self.canvas_width = int(canvas_width)
        self.canvas_height = int(canvas_height)
        self._times = deque(maxlen=self.window_size)
        self._dx = deque(maxlen=self.window_size)
        self._dy = deque(maxlen=self.window_size)
        self._yaw = deque(maxlen=self.window_size)
        self._pitch = deque(maxlen=self.window_size)
        self._roll = deque(maxlen=self.window_size)
        self._latest_status = "Collecting background optical flow"
        self._fig = None
        self._axes = None
        self._status_label = None
        self._lines: dict[str, Line2D] = {}

    def update(self, motion: CameraMotionFrame) -> None:
        """Append one frame of camera-motion signals."""
        camera = motion.camera
        self._times.append(float(motion.timestamp))
        if camera.valid:
            self._dx.append(float(camera.dx))
            self._dy.append(float(camera.dy))
            self._yaw.append(
                np.nan if camera.yaw_degrees is None else float(camera.yaw_degrees)
            )
            self._pitch.append(
                np.nan if camera.pitch_degrees is None else float(camera.pitch_degrees)
            )
            self._roll.append(
                np.nan if camera.roll_degrees is None else float(camera.roll_degrees)
            )
            if (camera.angle_method == "horizontal_fov_degrees"
                    and camera.horizontal_fov_degrees is not None):
                angle_source = (
                    f"equivalent angles, HFOV {float(camera.horizontal_fov_degrees):g}°"
                )
            elif camera.angle_method == "focal_length_px":
                angle_source = "equivalent angles, calibrated focal length"
            elif camera.angle_method == "affine_roll_only":
                angle_source = "roll only; configure focal length/FOV for yaw & pitch"
            else:
                angle_source = "angles unavailable"
            state = "stationary · " if camera.status == "stationary" else ""
            self._latest_status = (
                f"{state}{camera.inlier_ratio:.0%} inliers · "
                f"zoom {camera.scale:.4f}× · "
                f"{angle_source}"
            )
        else:
            self._dx.append(np.nan)
            self._dy.append(np.nan)
            self._yaw.append(np.nan)
            self._pitch.append(np.nan)
            self._roll.append(np.nan)
            self._latest_status = f"Camera estimate: {camera.status}"

    def panel_visible(self) -> bool:
        """Show the panel after it has received at least one frame."""
        return bool(self._times)

    def _setup_figure(self) -> None:
        self._fig, self._axes = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(self.canvas_width / 80, self.canvas_height / 80),
            dpi=80 * SS,
        )
        self._fig.suptitle(
            "Global background / camera motion",
            fontsize=9,
            fontweight="bold",
            y=0.985,
        )
        self._status_label = self._fig.text(
            0.5,
            0.885,
            self._latest_status,
            ha="center",
            va="center",
            fontsize=6.2,
        )
        labels = ("Image Δ (px)", "Equivalent angle (°)")
        for axis, label in zip(self._axes, labels):
            axis.set_ylabel(label, fontsize=6.5)
            axis.grid(True, alpha=0.25, linestyle="--", linewidth=0.45)
            axis.axhline(0.0, color="#777777", linewidth=0.55, alpha=0.65)
            axis.tick_params(labelsize=6.5)
        self._axes[-1].set_xlabel("Time (s)", fontsize=7)

        self._lines["dx"], = self._axes[0].plot(
            [], [], color="#1f77b4", linewidth=1.2, label="dx"
        )
        self._lines["dy"], = self._axes[0].plot(
            [], [], color="#ff7f0e", linewidth=1.2, label="dy"
        )
        angle_colors = {"yaw": "#2ca02c", "pitch": "#d62728", "roll": "#9467bd"}
        for name, color in angle_colors.items():
            self._lines[name], = self._axes[1].plot(
                [], [], color=color, linewidth=1.2, label=name
            )
        for axis in self._axes:
            axis.legend(loc="upper left", fontsize=6.0, frameon=False, ncol=3)
        self._fig.subplots_adjust(
            left=0.14, right=0.98, top=0.82, bottom=0.17, hspace=0.14
        )

    @staticmethod
    def _limits(
        *arrays: np.ndarray,
        minimum_half_range: float = 0.0,
    ) -> tuple[float, float]:
        finite = [array[np.isfinite(array)] for array in arrays if np.isfinite(array).any()]
        if not finite:
            return -max(1.0, minimum_half_range), max(1.0, minimum_half_range)
        values = np.concatenate(finite)
        low, high = float(values.min()), float(values.max())
        span = high - low
        margin = max(0.05, 0.12 * span, 0.1 * max(abs(low), abs(high)))
        lower, upper = low - margin, high + margin
        return min(lower, -minimum_half_range), max(upper, minimum_half_range)

    def render(self) -> Optional[np.ndarray]:
        """Render the current two-axis camera-motion panel as a BGR image."""
        if not self._times:
            return None
        if len(self._times) < 2:
            return self._empty_canvas()
        if self._fig is None:
            self._setup_figure()

        times = np.asarray(self._times, dtype=float)
        dx = np.asarray(self._dx, dtype=float)
        dy = np.asarray(self._dy, dtype=float)
        yaw = np.asarray(self._yaw, dtype=float)
        pitch = np.asarray(self._pitch, dtype=float)
        roll = np.asarray(self._roll, dtype=float)
        for name, values in (
            ("dx", dx), ("dy", dy), ("yaw", yaw), ("pitch", pitch), ("roll", roll)
        ):
            self._lines[name].set_data(times, values)

        latest = float(times[-1])
        earliest = float(times[0])
        left = max(earliest, latest - self.window_size / self.fps)
        if latest <= left:
            latest = left + 1.0 / self.fps
        self._axes[-1].set_xlim(left, latest)
        # Fixed minimum ranges prevent sub-pixel numerical noise from looking like a
        # large camera movement simply because Matplotlib zoomed tightly around zero.
        self._axes[0].set_ylim(*self._limits(dx, dy, minimum_half_range=1.0))
        self._axes[1].set_ylim(
            *self._limits(yaw, pitch, roll, minimum_half_range=0.05)
        )
        self._status_label.set_text(self._latest_status)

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
        message = "Collecting camera motion..."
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
        for values in (
            self._times, self._dx, self._dy, self._yaw, self._pitch, self._roll
        ):
            values.clear()
        if self._fig is not None:
            plt.close(self._fig)
        self._fig = None
        self._axes = None
        self._status_label = None
        self._lines.clear()
