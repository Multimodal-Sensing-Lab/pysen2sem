"""Geometric face normalization of the Face2PPG pipeline.

Face2PPG (Alvarez Casado and Bordallo Lopez, "Face2PPG: An Unsupervised Pipeline for
Blood Volume Pulse Extraction From Faces", IEEE Journal of Biomedical and Health
Informatics 27(11), 2023) does not average the skin color inside a face box. It warps
the face onto a fixed canonical face with a fixed triangle mesh, so that every pixel of
the result shows the same facial region in every frame, whatever the head pose or the
expression. Eyes, the inside of the mouth and the background stay outside the mesh.

The mesh is built on 85 points: the 68 points of the iBUG 300-W annotation, six points
on the cheeks and eleven points on the forehead, which the 68-point annotation does not
cover. The extra points are interpolated or extrapolated from the 68.

This module is a port of the normalization of the original Face2PPG code, with the
landmark detector left open: any source of 68 points works, and the 478-point face mesh
of [`FaceLandmarks`][pysen2sem.FaceLandmarks] is reduced to the 68 points here.
"""
import cv2
import numpy as np

__all__ = ["FaceNormalizer", "landmarks68_from_mesh", "extend_landmarks", "face_color_means"]

# Canonical 68-point face of the original code, in the unit square (x right, y down).
_CANONICAL_X = (
    0.0, 0.0031491, 0.017858, 0.04622, 0.098961, 0.17921, 0.27684, 0.38235, 0.5,
    0.61765, 0.72316, 0.82079, 0.90104, 0.95378, 0.98214, 0.99685, 1.0, 0.088736,
    0.15089, 0.24244, 0.33716, 0.4245, 0.5755, 0.66284, 0.75756, 0.84911, 0.91126,
    0.5, 0.5, 0.5, 0.5, 0.39488, 0.44559, 0.5, 0.55441, 0.60512,
    0.19216, 0.24772, 0.31339, 0.37289, 0.31022, 0.24375, 0.62711, 0.68661, 0.75228,
    0.80784, 0.75625, 0.68978, 0.30369, 0.37641, 0.4498, 0.5, 0.5502, 0.62359,
    0.69631, 0.62539, 0.55461, 0.5, 0.44539, 0.37461, 0.33321, 0.44905, 0.5,
    0.55095, 0.66679, 0.55199, 0.5, 0.44801,
)
_CANONICAL_Y = (
    0.18154, 0.3199, 0.4571, 0.59077, 0.71438, 0.82062, 0.90863, 0.97893, 1.0,
    0.97893, 0.90863, 0.82062, 0.71438, 0.59077, 0.4571, 0.3199, 0.18154, 0.083538,
    0.019965, 0.0, 0.013752, 0.052983, 0.052983, 0.013752, 0.0, 0.019965, 0.083538,
    0.15964, 0.24807, 0.33543, 0.4259, 0.48942, 0.50773, 0.52316, 0.50773, 0.48942,
    0.17046, 0.13783, 0.13864, 0.18552, 0.19548, 0.19453, 0.18552, 0.13864, 0.13783,
    0.17046, 0.19453, 0.19548, 0.64961, 0.62165, 0.60536, 0.61907, 0.60536, 0.62165,
    0.64961, 0.72347, 0.7562, 0.76236, 0.7562, 0.72347, 0.6535, 0.64844, 0.6545,
    0.64844, 0.6535, 0.68948, 0.69621, 0.68948,
)

# Fixed triangle mesh over the 85 points. The list of the original code has 131 entries,
# of which 126 are distinct: one triangle is listed six times, and drawing it again
# changes nothing. Eyes and the inside of the mouth are not covered.
_TRIANGLES = (
    (0, 1, 70), (0, 17, 36), (0, 70, 36), (1, 2, 70), (2, 70, 69), (2, 3, 69),
    (3, 4, 69), (4, 69, 48), (4, 5, 48), (5, 6, 48), (6, 48, 59), (6, 7, 59),
    (7, 59, 58), (7, 8, 58), (8, 58, 57), (8, 57, 56), (8, 9, 56), (9, 56, 55),
    (9, 10, 55), (10, 55, 54), (10, 11, 54), (11, 12, 54), (12, 54, 72), (12, 13, 72),
    (13, 14, 72), (14, 72, 73), (14, 15, 73), (73, 15, 16), (73, 45, 16), (45, 26, 16),
    (25, 26, 45), (25, 44, 45), (24, 25, 44), (23, 24, 44), (23, 43, 44), (22, 23, 43),
    (22, 42, 43), (22, 27, 42), (21, 22, 27), (21, 27, 39), (21, 38, 39), (20, 21, 38),
    (20, 37, 38), (19, 20, 37), (18, 19, 37), (18, 36, 37), (17, 18, 36), (36, 41, 70),
    (41, 68, 70), (40, 41, 68), (39, 40, 68), (28, 39, 68), (27, 28, 39), (27, 28, 42),
    (28, 42, 71), (42, 47, 71), (46, 47, 71), (46, 71, 73), (45, 46, 73), (71, 72, 73),
    (71, 72, 35), (29, 35, 71), (28, 29, 71), (28, 29, 68), (68, 69, 70), (31, 68, 69),
    (29, 31, 68), (29, 30, 31), (29, 30, 35), (30, 34, 35), (30, 33, 34), (30, 32, 33),
    (30, 31, 32), (31, 49, 69), (48, 49, 69), (31, 49, 50), (31, 32, 50), (32, 33, 50),
    (33, 50, 51), (33, 51, 52), (33, 34, 52), (34, 35, 52), (35, 52, 53), (35, 53, 72),
    (53, 54, 72), (53, 54, 64), (53, 64, 63), (52, 53, 63), (52, 63, 62), (51, 52, 62),
    (50, 51, 62), (50, 62, 61), (49, 50, 61), (49, 60, 61), (48, 49, 60), (48, 59, 60),
    (59, 60, 67), (58, 59, 67), (58, 66, 67), (57, 58, 66), (56, 57, 66), (56, 65, 66),
    (55, 56, 65), (55, 64, 65), (54, 55, 64), (0, 17, 74), (17, 18, 74), (18, 74, 75),
    (18, 19, 75), (19, 75, 76), (19, 20, 76), (20, 76, 77), (20, 21, 77), (21, 77, 78),
    (21, 78, 79), (21, 22, 79), (22, 79, 80), (22, 80, 81), (22, 23, 81), (23, 81, 82),
    (23, 24, 82), (24, 82, 83), (24, 25, 83), (25, 83, 84), (25, 26, 84), (16, 26, 84),
)

# MediaPipe face mesh index of each of the 68 points (iBUG 300-W order: jaw 0-16, brows
# 17-26, nose 27-35, eyes 36-47, outer lips 48-59, inner lips 60-67).
_FACEMESH_TO_68 = (
    162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365,
    397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296,
    334, 293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
    78, 82, 13, 312, 308, 317, 14, 87,
)

# Share of the height of the nose bridge (points 27 to 29) by which the forehead points
# lie above the brows, and the extra lift of the points over the middle of the forehead.
_FOREHEAD_LIFT = 1.5
_GRAY_FLOOR = 2


def landmarks68_from_mesh(mesh):
    """Reduce a MediaPipe face mesh to the 68 points of the iBUG 300-W annotation.

    Args:
        mesh (array-like): Face mesh of shape ``(468, 2)`` or ``(478, 2)`` in pixels, as
            given by [`FaceLandmarks`][pysen2sem.FaceLandmarks] (``keypoints.xy``).
            More columns (depth) are ignored.

    Returns:
        np.ndarray: The 68 points, shape ``(68, 2)``, jaw first and inner lips last.

    Raises:
        ValueError: If ``mesh`` has fewer than 468 points or fewer than two columns.
    """
    mesh = np.asarray(mesh, dtype=float)
    if mesh.ndim != 2 or mesh.shape[0] < 468 or mesh.shape[1] < 2:
        raise ValueError(f"expected a face mesh of shape (468, 2) or (478, 2), got {mesh.shape}")
    return mesh[list(_FACEMESH_TO_68), :2]


def extend_landmarks(points68, *, canonical=False):
    """Add the cheek and forehead points of Face2PPG to 68 face landmarks.

    The six cheek points (68 to 73) are midpoints between landmarks of the eyes, the
    nose and the jaw. The eleven forehead points (74 to 84) lie above the brows, lifted
    by 1.5 times the height of the nose bridge (points 27 to 29), a little more over the
    middle of the forehead. The lift is vertical in the image, as in the original code.

    Args:
        points68 (array-like): Landmarks of shape ``(68, 2)`` in pixels.
        canonical (bool, optional): Build the points of the canonical face, in which the
            original code anchors the two outer cheek points on jaw points 3 and 13
            instead of 2 and 14. Defaults to ``False``.

    Returns:
        np.ndarray: The 85 points, shape ``(85, 2)``.

    Raises:
        ValueError: If ``points68`` does not have shape ``(68, 2)``.
    """
    p = np.asarray(points68, dtype=float)
    if p.shape != (68, 2):
        raise ValueError(f"expected landmarks of shape (68, 2), got {p.shape}")
    jaw_right, jaw_left = (3, 13) if canonical else (2, 14)
    cheeks = [
        (p[36] + p[31]) / 2,
        (p[31] + p[3]) / 2,
        (p[36] + p[jaw_right]) / 2,
        (p[35] + p[45]) / 2,
        (p[35] + p[13]) / 2,
        (p[45] + p[jaw_left]) / 2,
    ]
    lift = (p[29, 1] - p[27, 1]) * _FOREHEAD_LIFT
    middle = (p[19, 1] + p[24, 1]) / 2
    forehead = [
        (p[17, 0], p[17, 1] - lift),
        (p[18, 0], p[18, 1] - lift),
        (p[19, 0], p[19, 1] - 1.05 * lift),
        (p[20, 0], middle - 1.10 * lift),
        (p[21, 0], middle - 1.13 * lift),
        (p[27, 0], middle - 1.15 * lift),
        (p[22, 0], middle - 1.13 * lift),
        (p[23, 0], middle - 1.10 * lift),
        (p[24, 0], p[24, 1] - 1.05 * lift),
        (p[25, 0], p[25, 1] - lift),
        (p[26, 0], p[26, 1] - lift),
    ]
    return np.vstack([p, cheeks, forehead])


class FaceNormalizer:
    """Warp a face onto the canonical face of Face2PPG with its fixed triangle mesh.

    Each triangle of the mesh is mapped with its own affine transform from the detected
    landmarks to the canonical ones, so the result has the same size and the same layout
    for every frame. Pixels outside the mesh (background, eyes, the inside of the mouth)
    are zero.

    Attributes:
        height (int): Height of the normalized face in pixels.
        width (int): Width of the normalized face in pixels, ``int(height / 1.1)``.
        canonical (np.ndarray): The 85 canonical points in the normalized face,
            shape ``(85, 2)``.
        mask (np.ndarray): Boolean array of shape ``(height, width)``, true where the
            mesh covers the normalized face.

    Example:
        ```python
        import pysen2sem as s2s
        from pysen2sem.signals import FaceNormalizer, face_color_means

        faces = s2s.FaceLandmarks()(frame, s2s.Face()(frame))
        normalized = FaceNormalizer()(frame, faces[0].keypoints.xy)
        r, g, b = face_color_means(normalized)["face"]
        ```

    See Also:
        [`Face2PPG`][pysen2sem.signals.Face2PPG]: the pipeline that uses this class.
    """

    def __init__(self, height=240):
        """Build the canonical face and plan the warp.

        Args:
            height (int, optional): Height of the normalized face in pixels. Defaults to
                ``240``, which is what the original code uses for 640 x 480 video (half
                of the shorter side of the frame).

        Raises:
            ValueError: If ``height`` is below 48 pixels.
        """
        height = int(height)
        if height < 48:
            raise ValueError(f"height must be at least 48 pixels, got {height}")
        self.height = height
        self.width = int(height / 1.1)
        # Placement of the 68 points inside the normalized face, as in the original
        # code: the face fills 92 % of the width and 72 % of the height, and the top
        # quarter is left for the forehead.
        x = np.array(_CANONICAL_X) * self.width * 0.92 + self.width / 25
        y = np.array(_CANONICAL_Y) * self.height * 0.72 + self.height / 4
        self.canonical = extend_landmarks(np.column_stack([x, y]), canonical=True)
        self._pieces, self.mask = self._plan()

    def _plan(self):
        """Fix, once, which pixels of the normalized face each triangle fills."""
        owner = np.zeros((self.height, self.width), np.int32)
        for number, triangle in enumerate(_TRIANGLES, start=1):
            corners = np.round(self.canonical[list(triangle)] * 16).astype(np.int32)
            cv2.fillConvexPoly(owner, corners, number, lineType=cv2.LINE_8, shift=4)
        pieces = []
        for number, triangle in enumerate(_TRIANGLES, start=1):
            rows, cols = np.nonzero(owner == number)
            if rows.size == 0:
                continue
            x0, x1, y0, y1 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
            target = (self.canonical[list(triangle)] - (x0, y0)).astype(np.float32)
            pieces.append((list(triangle), target, (int(x0), int(y0), int(x1), int(y1)),
                           owner[y0:y1, x0:x1] == number))
        return pieces, owner > 0

    def points(self, landmarks):
        """The 85 points of the mesh from any supported set of landmarks.

        Args:
            landmarks (array-like): ``(85, 2)`` points of the mesh, ``(68, 2)`` landmarks
                of the 300-W layout, or a MediaPipe face mesh of 468 or 478 points.

        Returns:
            np.ndarray: The 85 points, shape ``(85, 2)``, in the pixels of the frame.

        Raises:
            ValueError: If the number of points is not supported.
        """
        landmarks = np.asarray(landmarks, dtype=float)
        if landmarks.ndim != 2 or landmarks.shape[1] < 2:
            raise ValueError(f"expected landmarks of shape (n, 2), got {landmarks.shape}")
        count = landmarks.shape[0]
        if count == 85:
            return landmarks[:, :2]
        if count == 68:
            return extend_landmarks(landmarks[:, :2])
        if count >= 468:
            return extend_landmarks(landmarks68_from_mesh(landmarks))
        raise ValueError(f"expected 68, 85, 468 or 478 landmarks, got {count}")

    def __call__(self, frame, landmarks):
        """Warp the face of one frame onto the canonical face.

        Args:
            frame (np.ndarray): Image of shape ``(H, W, 3)``.
            landmarks (array-like): Landmarks of the face in the pixels of ``frame``,
                in any layout that [`points`][pysen2sem.signals.FaceNormalizer.points]
                accepts.

        Returns:
            np.ndarray: The normalized face, shape ``(height, width, 3)``, with the
                type and the channel order of ``frame``.
        """
        points = self.points(landmarks).astype(np.float32)
        face = np.zeros((self.height, self.width) + frame.shape[2:], frame.dtype)
        for triangle, target, (x0, y0, x1, y1), inside in self._pieces:
            source = points[triangle]
            (ax, ay), (bx, by), (cx, cy) = source
            if abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) < 1.0:
                continue                      # collapsed triangle: nothing to sample
            warp = cv2.getAffineTransform(source, target)
            patch = cv2.warpAffine(frame, warp, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
            face[y0:y1, x0:x1][inside] = patch[inside]
        return face


def face_color_means(face, *, order="bgr", grid=None):
    """Mean color of a normalized face: whole face, two halves and an optional grid.

    Pixels darker than a gray level of 3 are left out, as in the original code. This
    removes the area outside the mesh, which is black.

    Args:
        face (np.ndarray): Normalized face from
            [`FaceNormalizer`][pysen2sem.signals.FaceNormalizer], shape ``(H, W, 3)``.
        order (str, optional): Channel order of ``face``, ``"bgr"`` (OpenCV) or
            ``"rgb"``. Defaults to ``"bgr"``.
        grid (int, optional): If given, also return the means of ``grid x grid`` equal
            cells, row by row. Defaults to ``None``.

    Returns:
        dict: ``"face"``, ``"left"`` and ``"right"``, each an array ``(r, g, b)``, and
            ``"grid"`` of shape ``(grid * grid, 3)`` when ``grid`` is given. ``"left"``
            and ``"right"`` are the sides of the person, so ``"right"`` is the left half
            of the image. A part without valid pixels is ``nan``.

    Raises:
        ValueError: If ``order`` is not ``"bgr"`` or ``"rgb"``.
    """
    if order not in ("bgr", "rgb"):
        raise ValueError(f"order must be 'bgr' or 'rgb', got {order!r}")
    face = np.asarray(face)
    rgb = face[..., ::-1] if order == "bgr" else face
    gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
    valid = gray > _GRAY_FLOOR

    def mean(rows, cols):
        keep = valid[rows, cols]
        if not keep.any():
            return np.full(3, np.nan)
        return rgb[rows, cols][keep].mean(axis=0)

    height, width = valid.shape
    everything, half = slice(None), width // 2
    means = {"face": mean(everything, everything),
             "right": mean(everything, slice(0, half)),
             "left": mean(everything, slice(half, width))}
    if grid is not None:
        ys = np.linspace(0, height, int(grid) + 1).astype(int)
        xs = np.linspace(0, width, int(grid) + 1).astype(int)
        means["grid"] = np.array([mean(slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1]))
                                  for i in range(int(grid)) for j in range(int(grid))])
    return means
