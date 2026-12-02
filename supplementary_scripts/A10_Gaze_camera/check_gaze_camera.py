"""Compare default and image-size-matched camera parameters for ETH-XGaze."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_camera(path, w, h):
    # Approximate pinhole camera: square pixels, centered principal point,
    # focal length equal to image width, no lens distortion.
    path.write_text(
        f"image_width: {w}\nimage_height: {h}\n"
        "camera_matrix:\n  rows: 3\n  cols: 3\n"
        f"  data: [{float(w)}, 0.0, {w / 2}, 0.0, {float(w)}, {h / 2}, 0.0, 0.0, 1.0]\n"
        "distortion_coefficients:\n  rows: 1\n  cols: 5\n"
        "  data: [0.0, 0.0, 0.0, 0.0, 0.0]\n", encoding="utf-8"
    )


def camera_info(est):
    cam = est._estimator.camera
    return {"width": int(cam.width), "height": int(cam.height),
            "K": np.asarray(cam.camera_matrix).tolist(),
            "distortion": np.asarray(cam.dist_coefficients).ravel().tolist()}


def predict(est, image, box):
    # Same method and association threshold as FaceAnalysis.
    result = est.predict_faces(image=image, boxes=[box], min_iou=0.10)[0]
    if not result["available"]:
        return {"available": False, "yaw": None, "pitch": None,
                "iou": result.get("association_iou"), "vector": None}
    return {"available": True, "yaw": float(result["yaw"]),
            "pitch": float(result["pitch"]), "iou": float(result["association_iou"]),
            "vector": [float(v) for v in result["gaze_vector"]]}


def wrapped_difference(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def angular_difference(a, b):
    x, y = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(x, y) / (np.linalg.norm(x)*np.linalg.norm(y)), -1, 1))))


def record(fixture, key, box, image, old_yaw, old_pitch, default, matched):
    row = {"fixture": fixture, "sample": key, "width": image.shape[1], "height": image.shape[0],
           "box": json.dumps(box), "archived_yaw": old_yaw, "archived_pitch": old_pitch}
    for name, result in (("default", default), ("matched", matched)):
        for k, v in result.items():
            row[f"{name}_{k}"] = json.dumps(v) if k == "vector" and v is not None else v
    row["default_vs_archived_abs_yaw"] = abs(wrapped_difference(default["yaw"], old_yaw)) if default["available"] else None
    row["default_vs_archived_abs_pitch"] = abs(default["pitch"] - old_pitch) if default["available"] else None
    row["matched_minus_default_yaw"] = wrapped_difference(matched["yaw"], default["yaw"]) if default["available"] and matched["available"] else None
    row["matched_minus_default_pitch"] = matched["pitch"] - default["pitch"] if default["available"] and matched["available"] else None
    row["direction_change_deg"] = angular_difference(default["vector"], matched["vector"]) if default["available"] and matched["available"] else None
    return row


def stats(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(a):
        return None
    return {"count": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def summarize(rows):
    keys = ["archived_yaw", "archived_pitch", "default_yaw", "default_pitch", "matched_yaw", "matched_pitch",
            "default_vs_archived_abs_yaw", "default_vs_archived_abs_pitch", "matched_minus_default_yaw",
            "matched_minus_default_pitch", "direction_change_deg"]
    both = [r for r in rows if r["default_available"] and r["matched_available"]]
    return {"samples": len(rows), "default_available": sum(r["default_available"] for r in rows),
            "matched_available": sum(r["matched_available"] for r in rows), "paired_available": len(both),
            "statistics": {k: stats([r[k] for r in rows]) for k in keys},
            "paired_statistics": {k: stats([r[k] for r in both]) for k in keys}}


def make_estimators(cls, out, fixture, w, h):
    path = out / f"camera_{fixture}_{w}x{h}.yaml"
    write_camera(path, w, h)
    a = cls(mode="eth-xgaze", device="cpu", camera_path=None)
    b = cls(mode="eth-xgaze", device="cpu", camera_path=path)
    try:
        a.initialize()
        b.initialize()
        ca, cb = camera_info(a), camera_info(b)
        assert (cb["width"], cb["height"]) == (w, h), "Matched camera dimensions differ"
        assert np.allclose(cb["K"], [[w, 0, w/2], [0, w, h/2], [0, 0, 1]]), "Unexpected matched intrinsics"
        assert np.allclose(cb["distortion"], 0), "Unexpected distortion"
        assert Path(a.checkpoint_path).resolve() == Path(b.checkpoint_path).resolve(), "Checkpoints differ"
        meta = {"default_camera": ca, "matched_camera": cb, "checkpoint_name": Path(a.checkpoint_path).name,
                "checkpoint_sha256": sha256(a.checkpoint_path), "matched_camera_file": path.name}
        print(f"{fixture}: default camera {ca['width']}x{ca['height']}; matched {w}x{h}", flush=True)
        return a, b, meta
    except BaseException:
        a.close()
        b.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output-parent", type=Path, default=Path.home() / "gaze_camera_diagnostics")
    args = parser.parse_args()
    root = args.project.resolve()
    parent = args.output_parent.resolve()
    if parent == root or root in parent.parents:
        raise ValueError("Output must be outside the project directory")
    source = root / "src/physiotrack/face/gaze_estimation.py"
    rb = root / "validation/robustness"
    it = root / "validation/integration"
    rb_csv = rb / "results/robustness_results.csv"
    video_csv = it / "results/native_export/face_pipeline_frames.csv"
    video = it / "test_data/single_person/ravdess_single_person.mp4"
    for path in (source, rb_csv, video_csv, video):
        if not path.is_file():
            raise FileNotFoundError(path)
    rb_rows = read_csv(rb_csv)
    v_rows = read_csv(video_csv)
    if len(rb_rows) != 7 or rb_rows[0]["case_id"] != "baseline":
        raise ValueError("Expected seven ordered robustness cases with baseline first")
    if len(v_rows) != 429 or [int(r["frame_index"]) for r in v_rows] != list(range(429)):
        raise ValueError("Expected one native-export face record for every frame 0–428")
    if any(int(r["detected_faces"]) != 1 for r in rb_rows):
        raise ValueError("Expected one original face per robustness case")
    paths = [rb / "test_data/generated_controlled" / r["image_file"] for r in rb_rows]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    sys.path.insert(0, str(root / "src"))
    from physiotrack.face.gaze_estimation import GazeEstimator
    if Path(inspect.getfile(GazeEstimator)).resolve() != source.resolve():
        raise RuntimeError("Not importing the requested local project source")
    out = parent / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output directory: {out}", flush=True)
    meta = {"ptgaze_version": importlib.metadata.version("ptgaze"), "opencv_version": cv2.__version__,
            "numpy_version": np.__version__, "torch_version": importlib.metadata.version("torch"),
            "gaze_wrapper_sha256": sha256(source), "device": "cpu", "mode": "eth-xgaze",
            "min_association_iou": 0.10, "camera_assumption": "fx=fy=W, cx=W/2, cy=H/2, zero distortion; not physical calibration",
            "input_csv_sha256": {"robustness": sha256(rb_csv), "native_export": sha256(video_csv)}}
    rows = []
    # Preserve the original image order and use separate estimator state for each arm.
    a, b, meta["robustness"] = make_estimators(GazeEstimator, out, "robustness", 4160, 6240)
    try:
        for r, path in zip(rb_rows, paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (6240, 4160):
                raise ValueError(f"Unexpected image or dimensions: {path.name}")
            box = [float(r[f"box_{k}"]) for k in ("x1", "y1", "x2", "y2")]
            row = record("robustness", r["case_id"], box, image, float(r["gaze_estimation_yaw"]),
                         float(r["gaze_estimation_pitch"]), predict(a, image, box), predict(b, image, box))
            rows.append(row)
            print(f"{r['case_id']}: archived yaw={row['archived_yaw']:.2f}; default={row['default_yaw']}; matched={row['matched_yaw']}", flush=True)
    finally:
        a.close()
        b.close()
    with (out / "robustness_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Cannot open native-export video")
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (w, h) != (3840, 2160):
            raise ValueError(f"Unexpected video dimensions: {w}x{h}")
        a, b, meta["video"] = make_estimators(GazeEstimator, out, "video", w, h)
        video_results = []
        try:
            with (out / "video_comparison.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader()
                for i, r in enumerate(v_rows):
                    ok, image = cap.read()
                    if not ok or image.shape[:2] != (h, w):
                        raise RuntimeError(f"Cannot decode expected frame {i}")
                    box = [float(v) for v in json.loads(r["box"])]
                    row = record("video", i, box, image, float(r["face_features.gaze_estimation.yaw"]),
                                 float(r["face_features.gaze_estimation.pitch"]), predict(a, image, box), predict(b, image, box))
                    writer.writerow(row); f.flush(); video_results.append(row)
                    if i == 0 or (i + 1) % 25 == 0 or i == len(v_rows)-1:
                        print(f"Video: {i+1}/{len(v_rows)} frames", flush=True)
                if cap.read()[0]:
                    raise RuntimeError("Unexpected extra video frame")
        finally:
            a.close()
            b.close()
    finally:
        cap.release()
    summary = {"metadata": meta, "baseline": summarize(rows[:1]), "robustness_all": summarize(rows),
               "single_person_video": summarize(video_results), "complete": True}
    (out / "camera_comparison_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    for label in ("baseline", "single_person_video"):
        s = summary[label]
        print(f"\n{label}: {s['paired_available']}/{s['samples']} paired predictions")
        for k in ("archived_yaw", "default_yaw", "matched_yaw", "archived_pitch", "default_pitch", "matched_pitch"):
            v = s["statistics"][k]
            print(f"  {k} median: {v['median']:.4f}" if v else f"  {k}: unavailable")
    print(f"\nCOMPLETE: {out / 'camera_comparison_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
