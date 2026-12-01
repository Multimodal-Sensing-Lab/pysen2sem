"""Supplementary diagnostic on saved AFLW evaluation records.
Usage: python recompute_head_pose_geodesic.py PATH_TO_aflw_head_pose_results.csv --output summary.csv
Requires numpy, pandas, scipy. No inference or reference re-annotation.
The reference is reconstructed under the existing evaluator's sign mapping,
not a separately verified AFLW 3D rotation convention.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def analyze(path):
    df = pd.read_csv(path)
    df = df.loc[df['status'].eq('ok')].copy()
    cols = ['pitch', 'yaw', 'roll']
    # The model exports (-x, -y, z); invert these signs to reconstruct
    # Rz(z) @ Ry(y) @ Rx(x). Apply the same mapping to the evaluator's
    # converted reference angles, as a conditional diagnostic.
    matrices = []
    for prefix in ('gt', 'pred'):
        angles = df[[f'{prefix}_{a}' for a in cols]].to_numpy(float) * [-1, -1, 1]
        if not np.isfinite(angles).all():
            raise ValueError('Non-finite angles among successful predictions')
        matrices.append(Rotation.from_euler('xyz', angles, degrees=True))
    gt, pred = matrices
    err = np.rad2deg((gt.inv() * pred).magnitude())
    rel = np.einsum('nji,njk->nik', gt.as_matrix(), pred.as_matrix())
    trace_err = np.rad2deg(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2)-1)/2, -1, 1)))
    np.testing.assert_allclose(err, trace_err, atol=1e-7, rtol=0)
    pitch = df['pitch_error'].to_numpy() > 90
    roll = df['roll_error'].to_numpy() > 90
    groups = {'all_successful': np.ones(len(df), dtype=bool), 'both_pitch_and_roll_gt90': pitch & roll,
              'pitch_only_gt90': pitch & ~roll, 'roll_only_gt90': roll & ~pitch,
              'neither_pitch_nor_roll_gt90': ~pitch & ~roll}
    rows = []
    for name, mask in groups.items():
        a = err[mask]
        rows.append(dict(group=name, samples=len(a), mean_geodesic_deg=np.mean(a),
                         median_geodesic_deg=np.median(a), p95_geodesic_deg=np.percentile(a,95),
                         geodesic_gt90=int(np.sum(a > 90)), geodesic_le90=int(np.sum(a <= 90))))
    print(f'Pitch >90: {pitch.sum()}, Roll >90: {roll.sum()}, overlap: {(pitch & roll).sum()}')
    return pd.DataFrame(rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--output', type=Path, default=Path('head_pose_geodesic_summary.csv'))
    args = p.parse_args()
    summary = analyze(args.csv)
    summary.to_csv(args.output, index=False)
    print(summary.to_string(index=False))
