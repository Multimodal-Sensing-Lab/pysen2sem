#!/usr/bin/env python3
"""Track faces and separate their motion from background camera motion.

Track IDs are temporary associations within one video.  This example performs no face
recognition and does not determine anyone's identity.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pysen2sem as s2s


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = EXAMPLE_DIR / "data" / "students_face_tracking.mp4"
DEFAULT_OUTPUT = EXAMPLE_DIR / "results"
FACE_MODELS = s2s.Models.Detection.YOLO.FACE
DEFAULT_HORIZONTAL_FOV_DEGREES = 70.0
DEFAULT_STATIONARY_TRANSLATION_THRESHOLD_PX = 1.0
DEFAULT_STATIONARY_ROTATION_THRESHOLD_DEGREES = 0.05
DEFAULT_STATIONARY_SCALE_THRESHOLD = 0.001
DEFAULT_TRACK_RESIDUAL_DEADBAND_PX = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input video.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for the annotated video, JSON results, and CSV time series.",
    )
    parser.add_argument(
        "--model",
        choices=[m.name for m in FACE_MODELS],
        default="m_face",
        help="YOLO face checkpoint (default: m_face).",
    )
    parser.add_argument("--device", default="cpu", help="Face detector device: cpu, cuda, or 0.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument(
        "--tracker",
        choices=("ocsort", "bytetrack", "boosttrack"),
        default="ocsort",
        help="Tracking-by-detection backend (default: ocsort).",
    )
    parser.add_argument(
        "--motion-track-id",
        type=int,
        action="append",
        default=None,
        help=(
            "Track ID to include in the temporal motion overlay; repeat for several. "
            "By default the first three observed IDs are selected."
        ),
    )
    parser.add_argument(
        "--no-motion-overlay",
        action="store_true",
        help="Export motion signals without drawing either temporal plot on the video.",
    )
    parser.add_argument(
        "--motion-overlay-position",
        choices=("top_right", "bottom_right"),
        default="bottom_right",
        help="Corner for both motion panels (default: bottom_right).",
    )
    parser.add_argument(
        "--track-motion-signal",
        choices=("delta", "cumulative"),
        default="delta",
        help=(
            "Face-panel signal: adjusted per-frame delta (default) or cumulative "
            "trajectory. CSV/JSON always retain both."
        ),
    )
    parser.add_argument(
        "--camera-horizontal-fov",
        type=float,
        default=DEFAULT_HORIZONTAL_FOV_DEGREES,
        metavar="DEGREES",
        help=(
            f"Horizontal field of view used for equivalent yaw/pitch (default: "
            f"{DEFAULT_HORIZONTAL_FOV_DEGREES:g}, "
            "an explicit visualization assumption for the synthetic videos). Use your "
            "camera's actual calibrated value for other video."
        ),
    )
    parser.add_argument(
        "--camera-stationary-threshold-px",
        type=float,
        default=DEFAULT_STATIONARY_TRANSLATION_THRESHOLD_PX,
        metavar="PIXELS",
        help=(
            "Maximum reliable background displacement treated as stationary "
            f"(default: {DEFAULT_STATIONARY_TRANSLATION_THRESHOLD_PX:g} px/frame)."
        ),
    )
    parser.add_argument(
        "--track-residual-deadband-px",
        type=float,
        default=DEFAULT_TRACK_RESIDUAL_DEADBAND_PX,
        metavar="PIXELS",
        help=(
            "Residual face-centre displacement treated as detector/noise jitter "
            f"(default: {DEFAULT_TRACK_RESIDUAL_DEADBAND_PX:g} px/frame)."
        ),
    )
    parser.add_argument(
        "--strict-affine-compensation",
        action="store_true",
        help=(
            "Disable the example's stationary, aligned-parallax, and residual-noise "
            "adjustments; export and plot only the robust background-affine residual."
        ),
    )
    parser.add_argument(
        "--codec",
        choices=("mp4v", "avc1", "auto"),
        default="mp4v",
        help=(
            "Output codec (default: mp4v, broadly available). 'avc1' requests H.264; "
            "'auto' tries H.264 and then falls back to mp4v."
        ),
    )
    parser.add_argument("--show", action="store_true", help="Show a live window; press q to stop.")
    return parser.parse_args()


def write_tracks_csv(results, csv_path: Path) -> set[int]:
    """Write one row per tracked face per frame; return the observed track ids."""
    unique_ids: set[int] = set()
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "timestamp_seconds", "track_id",
                         "x1", "y1", "x2", "y2", "confidence", "class_id"])
        for frame in results:
            for inst in frame:
                if inst.id is None or inst.box is None:
                    continue
                unique_ids.add(inst.id)
                x1, y1, x2, y2 = (round(float(v), 3) for v in inst.box)
                writer.writerow([
                    frame.meta.frame_index,
                    round(frame.meta.timestamp, 6),
                    inst.id, x1, y1, x2, y2,
                    "" if inst.confidence is None else round(float(inst.confidence), 6),
                    inst.cls,
                ])
    return unique_ids


def _csv_value(value):
    """Keep missing signals blank and make floating-point CSV values compact."""
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 8)
    return value


def _xy(record: dict, name: str) -> tuple[object, object]:
    value = record.get(name)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return "", ""
    return _csv_value(value[0]), _csv_value(value[1])


def write_motion_csvs(results, camera_csv: Path, face_csv: Path) -> None:
    """Export global-camera and camera-compensated per-face time series."""
    with camera_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "timestamp_seconds", "valid", "status",
            "dx_px", "dy_px", "image_rotation_degrees", "scale",
            "fitted_dx_px", "fitted_dy_px", "fitted_rotation_degrees",
            "fitted_scale",
            "yaw_degrees", "pitch_degrees", "roll_degrees", "angle_method",
            "focal_length_x_px", "focal_length_y_px", "horizontal_fov_degrees",
            "tracked_features", "inlier_features", "inlier_ratio",
        ])
        for frame in results:
            if frame.motion is None:
                continue
            camera = frame.motion["camera"]
            writer.writerow([
                frame.meta.frame_index,
                _csv_value(frame.meta.timestamp),
                camera["valid"],
                camera["status"],
                *(_csv_value(camera.get(name)) for name in (
                    "dx_px", "dy_px", "rotation_degrees", "scale",
                    "fitted_dx_px", "fitted_dy_px", "fitted_rotation_degrees",
                    "fitted_scale",
                    "yaw_degrees", "pitch_degrees", "roll_degrees", "angle_method",
                )),
                *_xy(camera, "focal_length_px"),
                _csv_value(camera.get("horizontal_fov_degrees")),
                *(_csv_value(camera.get(name)) for name in (
                    "tracked_features", "inlier_features", "inlier_ratio",
                )),
            ])

    with face_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frame_index", "timestamp_seconds", "track_id",
            "center_x_px", "center_y_px", "center_x_normalized", "center_y_normalized",
            "observed_dx_px", "observed_dy_px", "camera_dx_px", "camera_dy_px",
            "raw_affine_residual_dx_px", "raw_affine_residual_dy_px",
            "effective_camera_dx_px", "effective_camera_dy_px",
            "stationary_adjustment_dx_px", "stationary_adjustment_dy_px",
            "parallax_adjustment_dx_px", "parallax_adjustment_dy_px",
            "noise_suppression_dx_px", "noise_suppression_dy_px",
            "compensation_method",
            "residual_dx_px", "residual_dy_px",
            "residual_dx_normalized", "residual_dy_normalized",
            "cumulative_residual_x_normalized", "cumulative_residual_y_normalized",
            "residual_speed_px_s", "residual_log_scale",
            "residual_log_scale_per_second",
        ])
        for frame in results:
            if frame.motion is None:
                continue
            for track in frame.motion["tracks"]:
                writer.writerow([
                    frame.meta.frame_index,
                    _csv_value(frame.meta.timestamp),
                    track["track_id"],
                    *_xy(track, "center_px"),
                    *_xy(track, "center_normalized"),
                    *_xy(track, "observed_delta_px"),
                    *_xy(track, "camera_delta_px"),
                    *_xy(track, "raw_residual_delta_px"),
                    *_xy(track, "effective_camera_delta_px"),
                    *_xy(track, "stationary_adjustment_px"),
                    *_xy(track, "parallax_adjustment_px"),
                    *_xy(track, "noise_suppression_px"),
                    track.get("compensation_method", "affine"),
                    *_xy(track, "residual_delta_px"),
                    *_xy(track, "residual_delta_normalized"),
                    *_xy(track, "cumulative_residual_normalized"),
                    _csv_value(track["residual_speed_px_s"]),
                    _csv_value(track["residual_log_scale"]),
                    _csv_value(track["residual_log_scale_per_second"]),
                ])


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.conf <= 1.0 or not 0.0 <= args.iou <= 1.0:
        raise SystemExit("--conf and --iou must be between 0 and 1")
    if not 0.0 < args.camera_horizontal_fov < 180.0:
        raise SystemExit("--camera-horizontal-fov must be between 0 and 180 degrees")
    if args.camera_stationary_threshold_px < 0.0:
        raise SystemExit("--camera-stationary-threshold-px must be non-negative")
    if args.track_residual_deadband_px < 0.0:
        raise SystemExit("--track-residual-deadband-px must be non-negative")
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input video does not exist: {input_path}")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Face detection + tracking is plain composition: the face detector supplies
    # the boxes and the tracker associates them over time. The Video pipeline runs
    # both, draws the overlays, and exports one Result per frame. With
    # camera_motion=True it also uses background optical flow (excluding those boxes)
    # to separate each tracked face's observed centre motion into camera-predicted
    # and residual components.
    detector = s2s.Face(
        model=FACE_MODELS[args.model],
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    tracker = s2s.Tracker(s2s.TrackerConfig(
        tracker_type=args.tracker,
        classes=[0],
        show_original_tracks=True,
        show_all_trails=True,
        enable_subject_lock=False,
    ))
    strict = args.strict_affine_compensation
    video = s2s.Video(
        source=input_path,
        detector=detector,
        tracker=tracker,
        output_dir=output_dir,
        output_codec=args.codec,
        verbose=True,
        show=args.show,
        camera_motion=True,
        camera_horizontal_fov_degrees=args.camera_horizontal_fov,
        camera_stationary_translation_threshold_px=(
            0.0 if strict else args.camera_stationary_threshold_px
        ),
        camera_stationary_rotation_threshold_degrees=(
            0.0 if strict else DEFAULT_STATIONARY_ROTATION_THRESHOLD_DEGREES
        ),
        camera_stationary_scale_threshold=(
            0.0 if strict else DEFAULT_STATIONARY_SCALE_THRESHOLD
        ),
        foreground_parallax_compensation=not strict,
        track_residual_deadband_px=(
            0.0 if strict else args.track_residual_deadband_px
        ),
        plot_camera_motion=not args.no_motion_overlay,
        camera_motion_position=args.motion_overlay_position,
        plot_track_motion=not args.no_motion_overlay,
        track_motion_ids=args.motion_track_id,
        track_motion_signal=args.track_motion_signal,
        track_motion_position=args.motion_overlay_position,
    )

    # Make both bottom-right panels smaller.
    if video.camera_motion_plotter is not None:
        video.camera_motion_plotter.canvas_width = 350
        video.camera_motion_plotter.canvas_height = 168
    if video.track_motion_plotter is not None:
        video.track_motion_plotter.canvas_width = 350
        video.track_motion_plotter.canvas_height = 168

    output_video = output_dir / f"{input_path.stem}_tracked_motion.mp4"
    output_json = output_dir / f"{input_path.stem}_motion_result.json"
    results = video.run(output_video, output_json)

    tracks_csv = output_dir / f"{input_path.stem}_tracks.csv"
    unique_ids = write_tracks_csv(results, tracks_csv)
    camera_csv = output_dir / f"{input_path.stem}_camera_motion.csv"
    face_motion_csv = output_dir / f"{input_path.stem}_face_motion.csv"
    write_motion_csvs(results, camera_csv, face_motion_csv)

    print(f"\nProcessed frames: {len(results)}")
    print(f"Temporary IDs observed: {sorted(unique_ids)}")
    print(f"Annotated video:  {output_video}")
    print(f"Per-frame JSON:   {output_json}")
    print(f"Track CSV:        {tracks_csv}")
    print(f"Camera motion:    {camera_csv}")
    print(f"Face motion:      {face_motion_csv}")
    print(
        "Compensation:     "
        + (
            "strict background affine"
            if strict
            else "affine + stationary/noise gates + aligned-parallax heuristic"
        )
    )
    print(
        "Note: track IDs are temporary within-video associations, not recognized "
        "identities. Raw camera compensation uses a robust 2-D background affine "
        "estimate, not true 3-D camera pose. The optional aligned-parallax correction "
        "can also remove real subject motion parallel to strong camera motion, so the "
        "raw residual and each adjustment are retained in JSON/CSV. Yaw/pitch are "
        "equivalent image-motion "
        f"angles using an assumed {args.camera_horizontal_fov:g}° horizontal FOV. "
        "The synthetic clip has no ground truth, so this is a qualitative example "
        "rather than an accuracy measurement."
    )


if __name__ == "__main__":
    main()
