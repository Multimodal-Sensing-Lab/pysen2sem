"""Heart rate of a whole face recording with the Face2PPG pipeline.

Face video -> face mesh -> geometrically normalized face -> mean color per frame ->
rPPG method -> detrending and band-pass -> heart rate per window.

The video is read once. The color trace of the normalized face is then converted with
every method of the framework, so the methods can be compared on the same recording
without another pass over the video.

Usage:
    python face2ppg_offline.py face_video.mp4
    python face2ppg_offline.py face_video.mp4 --method OMIT --device cuda --output_dir output
"""

import argparse
from pathlib import Path

import numpy as np
from pysen2sem.signals import Face2PPG, RPPG_METHODS, bvp_snr, bvp_to_hr, rgb_to_bvp


def run(video_path, method="POS", device="cpu", fps=None, output_dir=None):
    pipeline = Face2PPG(method, device=device)
    result = pipeline.run(video_path, fps=fps)
    seconds = result.rgb.shape[1] / result.fps
    print(f"{Path(video_path).name}: {result.rgb.shape[1]} frames at {result.fps:.2f} fps "
          f"({seconds:.1f} s), face measured in {100 * result.valid.mean():.1f} % of the frames, "
          f"{pipeline.detections} detection(s)")
    print(f"{result.method}: mean heart rate {result.mean_hr:.1f} bpm over {len(result.hr)} windows "
          f"(min {result.hr.min():.1f}, max {result.hr.max():.1f})")

    print("\nAll methods on the same color trace:")
    print(f"{'method':<8}{'mean HR (bpm)':>15}{'SNR (dB)':>10}")
    for name in RPPG_METHODS:
        bvp = rgb_to_bvp(result.rgb, result.fps, name)
        hr, _ = bvp_to_hr(bvp, result.fps)
        snr = bvp_snr(bvp, result.fps, float(np.mean(hr)))
        print(f"{name:<8}{np.mean(hr):>15.1f}{snr:>10.1f}")

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem
        np.savetxt(output_dir / f"{stem}_heart_rate.csv", np.column_stack([result.times, result.hr]),
                   delimiter=",", header="time_s,heart_rate_bpm", comments="", fmt="%.3f")
        np.savetxt(output_dir / f"{stem}_pulse.csv",
                   np.column_stack([np.arange(len(result.bvp)) / result.fps, result.bvp, result.rgb.T]),
                   delimiter=",", header="time_s,bvp,r,g,b", comments="", fmt="%.5f")
        print(f"\nSaved the heart rate and the pulse signal to {output_dir}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video_path", help="face video file")
    ap.add_argument("--method", default="POS", choices=sorted(RPPG_METHODS), help="rPPG method")
    ap.add_argument("--device", default="cpu", help="device of the face detector, for example cpu or cuda")
    ap.add_argument("--fps", type=float, default=None, help="frame rate, when the file does not give it")
    ap.add_argument("--output_dir", default=None, help="folder for the CSV files")
    a = ap.parse_args()
    run(a.video_path, a.method, a.device, a.fps, a.output_dir)
