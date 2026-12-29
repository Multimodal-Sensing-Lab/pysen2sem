"""Image-quality indicators of detected faces."""
import cv2

from ..core.boxes import box_truncation, clip_box
from .base import FaceStage

__all__ = ["FaceQuality"]


class FaceQuality(FaceStage):
    """Image quality of each face crop: brightness, sharpness, relative size and truncation.

    A model-free face stage for screening faces before trusting downstream measures
    (landmarks, expression, rPPG): dark, blurred, tiny or cut faces are the usual cause
    of unreliable results. Each face gets ``quality = {"brightness", "sharpness",
    "area_ratio", "truncation"}``:

    - ``brightness`` -- mean grey level of the crop in ``[0, 1]``.
    - ``sharpness`` -- variance of the Laplacian of the grey crop (Pech-Pacheco et al.,
      ICPR 2000; ranked among the most reliable focus measures by Pertuz et al.,
      Pattern Recognition 2013). The crop is first resized to 112 x 112 px, so the value
      compares focus across faces of different sizes rather than their resolution.
    - ``area_ratio`` -- face box area over frame area.
    - ``truncation`` -- fraction of the square face window that lies outside the frame
      ([`box_truncation`][pysen2sem.core.boxes.box_truncation], with the window of
      [`FaceLandmarks`][pysen2sem.FaceLandmarks]). It is 0 for a face inside the frame.
      A face that is cut by the image border still gets head angles, and often a mesh
      and an expression, and nothing marks them as unreliable. For a face box of the
      usual proportions, the box reaches a side border of the image at a truncation of
      about 0.15 to 0.2. In the example video of the project in which the head is still
      and the camera moves, no head angle of the whole face is more than 10 degrees
      from its usual value, against 70 % of the samples with a truncation above 0.15
      (see the face validation guide). ``FaceQuality.MAX_TRUNCATION`` is 0.15, and the
      eye openness and head orientation series of ``pysen2sem.signals`` leave the faces
      above it out.

    Example:
        ```python
        import pysen2sem as s2s

        faces = s2s.FaceQuality()(frame, s2s.Face()(frame))
        sharp = [f for f in faces if f.quality["sharpness"] > 100]
        whole = [f for f in faces if f.quality["truncation"] <= s2s.FaceQuality.MAX_TRUNCATION]
        ```
    """

    provides = "quality"
    #: Side of the square the crop is resized to before measuring sharpness.
    SHARPNESS_SIZE = 112
    #: Side of the square face window relative to the longer box side, for the truncation.
    WINDOW_SCALE = 1.25
    #: Truncation above which a face counts as cut by the image border.
    MAX_TRUNCATION = 0.15

    def __init__(self):
        """Create the stage (it has no model or options)."""
        super().__init__()

    def _infer_batch(self, frames, faces):
        values = []
        for frame, frame_faces in zip(frames, faces):
            frame_area = float(frame.shape[0] * frame.shape[1])
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_values = []
            for face in frame_faces:
                box = clip_box(face.box, frame.shape)
                if box is None:
                    frame_values.append(None)
                    continue
                x1, y1, x2, y2 = box
                crop = gray[y1:y2, x1:x2]
                fixed = cv2.resize(crop, (self.SHARPNESS_SIZE, self.SHARPNESS_SIZE),
                                   interpolation=cv2.INTER_AREA)
                frame_values.append({
                    "brightness": float(crop.mean() / 255.0),
                    "sharpness": float(cv2.Laplacian(fixed, cv2.CV_64F).var()),
                    "area_ratio": float((x2 - x1) * (y2 - y1) / frame_area),
                    "truncation": box_truncation(face.box, frame.shape, self.WINDOW_SCALE),
                })
            values.append(frame_values)
        return values
