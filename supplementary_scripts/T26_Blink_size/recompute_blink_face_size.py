"""Reproduce Table 26 from archived benchmark counts and controlled reference boxes.
Reconstructed table-generation script, not the historical source file.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('validation_zip', type=Path)
    p.add_argument('output_dir', type=Path)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    keys = ['video_id', 'person_id']
    coords = ['bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2']
    with ZipFile(a.validation_zip) as z:
        names = [n for n in z.namelist() if Path(n).name.startswith('eye_openness_blink_component_results_part') and n.endswith('.csv')]
        if not names: raise ValueError('Missing component records')
        d = pd.concat([pd.read_csv(z.open(n), usecols=keys+coords) for n in sorted(names)], ignore_index=True)
        n = next(n for n in z.namelist() if Path(n).name == 'mpeblink_test_sequence_results.csv')
        r = pd.read_csv(z.open(n))
    w = d.bbox_x2-d.bbox_x1; h = d.bbox_y2-d.bbox_y1
    valid = (w>0)&(h>0)&np.isfinite(w)&np.isfinite(h)
    d = d.loc[valid, keys].copy(); d['face_size_pixels'] = np.sqrt(w[valid]*h[valid])
    med = d.groupby(keys, as_index=False).face_size_pixels.median().rename(columns={'face_size_pixels':'median_face_size_pixels'})
    g = r.merge(med,on=keys,how='outer',validate='one_to_one',indicator=True)
    if not g['_merge'].eq('both').all(): raise ValueError('Sequence coverage mismatch')
    g = g.drop(columns='_merge').rename(columns={'true_positive':'tp','false_positive':'fp','false_negative':'fn'})
    den = 2*g.tp+g.fp+g.fn
    g['f1_percent'] = 200*g.tp/den.where(den>0)
    labels = ['<64','64–<128','128–<256','>=256']
    g['size_group'] = pd.cut(g.median_face_size_pixels,[0,64,128,256,np.inf],labels=labels,right=False)
    out = g.groupby('size_group',observed=True).agg(sequences=('video_id','size'),tp=('tp','sum'),fp=('fp','sum'),fn=('fn','sum')).reset_index()
    out['f1_percent'] = 200*out.tp/(2*out.tp+out.fp+out.fn)
    g.to_csv(a.output_dir/'blink_sequence_f1_and_face_size.csv',index=False)
    out.to_csv(a.output_dir/'blink_face_size_groups.csv',index=False)
    print(out.to_string(index=False)); print('Defined sequence F1:',g.f1_percent.count(),'mean:',g.f1_percent.mean(),'median:',g.f1_percent.median())
if __name__ == '__main__': main()
