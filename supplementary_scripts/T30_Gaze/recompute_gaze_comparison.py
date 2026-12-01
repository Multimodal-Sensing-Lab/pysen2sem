"""Reproduce Table 30 from archived standalone and integrated gaze vectors.
Reconstructed table-generation script, not the historical source file.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def angle(a,b):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    na=np.linalg.norm(a,axis=1); nb=np.linalg.norm(b,axis=1)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (na>0).all() and (nb>0).all()): raise ValueError('Invalid gaze vector')
    return np.degrees(np.arccos(np.clip(np.sum((a/na[:,None])*(b/nb[:,None]),axis=1),-1,1)))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('validation_zip',type=Path); p.add_argument('output_dir',type=Path); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    with ZipFile(a.validation_zip) as z:
        def read(name): return pd.read_csv(z.open(next(n for n in z.namelist() if Path(n).name==name)))
        s=read('mpiifacegaze_ethxgaze_per_sample.csv'); i=read('gaze_estimation_component_results.csv')
    keys=['participant','image_relative_path']; gt=['gt_x','gt_y','gt_z']; pr=['pred_x','pred_y','pred_z']; iv=['gaze_x','gaze_y','gaze_z']
    if s.duplicated(keys).any(): raise ValueError('Duplicate benchmark annotation')
    ss=s.loc[s.status.eq('success')].copy(); ss['error']=angle(ss[gt],ss[pr])
    ii=i.loc[i.gaze_estimation_available.eq(True)].copy()
    if ii.duplicated(keys).any(): raise ValueError('Multiple available vectors for a single image; selection rule needed')
    ii=ii.merge(s[keys+gt],on=keys,how='left',validate='one_to_one'); ii['error']=angle(ii[gt],ii[iv])
    def row(name,d): return dict(inference_path=name,images=len(d),mean_deg=d.error.mean(),median_deg=d.error.median())
    out=pd.DataFrame([row('Standalone benchmark',ss),row('Integrated path',ii)])
    pair=ss[keys+['error']].merge(ii[keys+['error']],on=keys,suffixes=('_standalone','_integrated'),validate='one_to_one')
    print(out.to_string(index=False)); print('Paired:',len(pair),pair[['error_standalone','error_integrated']].mean().to_dict()); print('Multi-face exclusions:',int((ii.face_count>1).sum()),'remaining mean:',ii.loc[ii.face_count==1,'error'].mean())
    out.to_csv(a.output_dir/'gaze_integrated_comparison.csv',index=False); pair.to_csv(a.output_dir/'gaze_paired_errors.csv',index=False)
if __name__=='__main__': main()
