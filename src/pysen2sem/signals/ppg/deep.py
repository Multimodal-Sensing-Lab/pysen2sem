"""Pulse signal from face crops with a trained network.

The six methods of [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp] combine the mean color
of the face with fixed rules. A trained network reads the pixels of the face instead.
This module holds the input that such a network expects,
[`face_oval_crop`][pysen2sem.signals.face_oval_crop], and a runner for the network of
Contrast-Phys (Sun and Li, 2022), [`ContrastPhys`][pysen2sem.signals.ContrastPhys].

The runner loads a weight file that you give. The accuracy of a trained network depends
on its training data, so validate a weight file on your own recordings before you rely
on it. PyTorch is imported when the runner is created, not when the package is imported.
"""
import os

import cv2
import numpy as np

from pysen2sem.signals.filters import bandpass_filter
from pysen2sem.signals.ppg.constants import HR_BAND

__all__ = ["FACE_OVAL", "face_oval_crop", "ContrastPhys"]

# Ring of the face oval in the MediaPipe face mesh (FACEMESH_FACE_OVAL, in order).
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109)


def face_oval_crop(frame, mesh, size=72):
    """Crop the face oval of a frame, on a black background.

    The pixels outside the oval of the face mesh are set to zero. The bounding box of
    the oval is then resized to a square, without keeping its aspect ratio.

    Args:
        frame (np.ndarray): BGR frame of shape ``(H, W, 3)``.
        mesh (np.ndarray): Face mesh in pixels, shape ``(478, 2)`` or ``(468, 2)``, as
            [`FaceLandmarks`][pysen2sem.FaceLandmarks] returns it.
        size (int, optional): Side of the output in pixels. Defaults to ``72``.

    Returns:
        np.ndarray: RGB image of shape ``(size, size, 3)``, ``uint8``. It is black when
            the oval lies outside the frame.

    Example:
        ```python
        import pysen2sem as s2s
        from pysen2sem.signals import face_oval_crop

        boxes = s2s.Face()(frame).boxes
        mesh = s2s.FaceLandmarks()(frame, boxes[:1])[0].keypoints.xy
        crop = face_oval_crop(frame, mesh)               # (72, 72, 3), RGB
        ```
    """
    ring = np.asarray(mesh, dtype=float)[list(FACE_OVAL), :2].astype(np.int32)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, ring, 1)
    masked = frame * mask[:, :, None]
    x0, y0 = np.clip(ring.min(axis=0), 0, None)
    x1, y1 = np.minimum(ring.max(axis=0), (frame.shape[1], frame.shape[0]))
    patch = masked[y0:max(y1, 1), x0:max(x1, 1)]
    if patch.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


class ContrastPhys:
    """Pulse signal from face crops with the network of Contrast-Phys.

    The video is cut into chunks of ``chunk`` frames that do not overlap. When the
    length is not a multiple of ``chunk``, a last chunk is aligned to the end of the
    video and only its new samples are kept. The network standardizes each chunk, so
    the scale of the output can change at a chunk border.

    Attributes:
        chunk (int): Number of frames of one chunk.
        batch_size (int): Number of chunks in one call of the network.
        device (torch.device): Device of the network.

    Example:
        ```python
        from pysen2sem.signals import ContrastPhys, Face2PPG, bvp_to_hr

        result = Face2PPG(crops=72).run("subject.mp4")
        model = ContrastPhys("contrastphys.pt", device="cuda")
        bvp = model.predict(result.crops, result.fps)
        hr, times = bvp_to_hr(bvp, result.fps)           # beats per minute
        ```

    Note:
        The frame rate is not changed. Give the frames at the rate of the videos the
        weights were trained on.

    See Also:
        [`Face2PPG`][pysen2sem.signals.Face2PPG]: collects the crops with
            ``Face2PPG(crops=72)``.
    """

    def __init__(self, weights, *, device="cpu", chunk=300, batch_size=4):
        """Load the network.

        Args:
            weights (str | os.PathLike): Weight file: a PyTorch state dictionary of the
                network of Contrast-Phys with a spatial grid of 2 x 2.
            device (str | torch.device, optional): Device of the network. Defaults to
                ``"cpu"``.
            chunk (int, optional): Number of frames of one chunk. Defaults to ``300``.
            batch_size (int, optional): Number of chunks in one call of the network.
                It changes the memory use and not the result. Defaults to ``4``.

        Raises:
            ImportError: If PyTorch is not installed.
            ValueError: If ``chunk`` is below 8 or ``batch_size`` is below 1.
            RuntimeError: If the weight file does not fit the network.
        """
        if chunk < 8:
            raise ValueError(f"chunk must be at least 8 frames, got {chunk}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        import torch

        from pysen2sem.modules.ContrastPhys import ContrastPhysNet

        self.chunk = int(chunk)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        network = ContrastPhysNet(spatial=2)
        network.load_state_dict(torch.load(os.fspath(weights), map_location="cpu", weights_only=True))
        self._network = network.to(self.device).eval()
        self._torch = torch

    def predict(self, crops, fps=None, band=HR_BAND):
        """Pulse signal of a sequence of face crops.

        Args:
            crops (np.ndarray): RGB face crops of shape ``(N, H, W, 3)`` with values
                from 0 to 255, as [`face_oval_crop`][pysen2sem.signals.face_oval_crop]
                returns them.
            fps (float, optional): Frame rate of the crops in Hz. When given, the
                output is band-pass filtered to ``band``, like the output of
                [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp]. Defaults to ``None``,
                which returns the output of the network.
            band (tuple[float, float], optional): Heart rate band in Hz. Defaults to
                [`HR_BAND`][pysen2sem.signals.ppg.constants.HR_BAND].

        Returns:
            np.ndarray: Pulse signal with one sample for each crop, shape ``(N,)``.

        Raises:
            ValueError: If ``crops`` has another shape or fewer frames than one chunk.
        """
        crops = np.asarray(crops)
        if crops.ndim != 4 or crops.shape[-1] != 3:
            raise ValueError(f"crops must have the shape (N, H, W, 3), got {crops.shape}")
        count = len(crops)
        if count < self.chunk:
            raise ValueError(f"the network needs at least {self.chunk} frames, got {count}")
        full, rest = divmod(count, self.chunk)
        starts = [index * self.chunk for index in range(full)] + ([count - self.chunk] if rest else [])
        torch, outputs = self._torch, []
        with torch.no_grad():
            for first in range(0, len(starts), self.batch_size):
                batch = np.stack([crops[start:start + self.chunk]
                                  for start in starts[first:first + self.batch_size]])
                video = torch.from_numpy(np.ascontiguousarray(batch.transpose(0, 4, 1, 2, 3)))
                signals = self._network(video.to(self.device, dtype=torch.float32))
                outputs.append(signals[:, -1].cpu().numpy())        # mean of the grid
        outputs = np.concatenate(outputs).astype(float)
        pulse = outputs[:full].reshape(-1)
        if rest:
            pulse = np.concatenate([pulse, outputs[-1][-rest:]])
        if fps is not None:
            pulse = bandpass_filter(pulse, band[0], band[1], fps)
        return pulse
