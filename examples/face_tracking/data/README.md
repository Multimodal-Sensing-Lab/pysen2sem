# Bundled face-tracking media

This directory contains three 10-second synthetic clips generated through Google
Gemini and supplied by the project contributor. Each file is 1280×720 at 24 FPS (240
video frames) and carries a `Google` MP4 encoder tag.

| File | Intended diagnostic scene |
| --- | --- |
| `students_face_tracking.mp4` | Two students at a library table; a general multi-face tracking example. |
| `static_person_camera_moved.mp4` | A seated central person is intended to keep the head and upper body still while the camera moves left, returns to centre, moves right, returns, then moves vertically and diagonally. This isolates strong camera motion and foreground/background parallax. |
| `static_camera_person_head_motion.mp4` | The classroom and camera are intended to remain fixed while the central person makes clear head motions around pitch, yaw, and roll. This checks whether subject motion remains after camera compensation. |

`students_face_tracking.mp4` was generated on **August 13, 2026**. The contributor
confirmed that its people and scene imagery came from **Nano Banana 2** (**Gemini 3.1
Flash Image**); its separate video-animation model was not recorded. The exact Gemini
model and generation dates for the two motion-diagnostic clips were not recorded, so
the manifest does not infer them.

The scenario descriptions above are generation intent, not frame-level ground truth.
Synthetic animation can contain small unintended movements, deformation, or texture
shimmer, and detector boxes can jitter. The clips therefore support regression checks
and qualitative examples, not numerical accuracy claims about camera pose or head
motion.

All depicted people, faces, and personal traits are computer-generated; no real living
person is represented, and any resemblance is coincidental. The contributor dedicates
any copyright and related rights they hold in the media files under **CC0 1.0
Universal**, while the repository's code and documentation remain
GPL-3.0-or-later. The supplied MP4s were copied without transcoding, preserving their
encoder metadata and any embedded SynthID, if present; the watermark has not been
independently verified here.

See [Example Assets & Licensing](../README.md#example-assets--licensing) for the full
notice and [`MEDIA.yml`](MEDIA.yml) for the checksum and structured provenance. For
formal validation, use an appropriately licensed dataset with annotations and a
documented evaluation protocol.
