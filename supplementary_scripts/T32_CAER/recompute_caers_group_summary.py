"""Reproduce Table 32 from saved per-image CAER-S visual diagnostics.
Aggregates saved per-image measurements.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('measurements',type=Path,nargs='?',default=Path(__file__).resolve().parent/'caers_visual_per_image.csv'); p.add_argument('output_dir',type=Path,nargs='?',default=Path(__file__).resolve().parent); a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.measurements)
    if d.relative_path.duplicated().any(): raise ValueError('Duplicate image')
    cols=['width','height','gray_mean','gray_std','laplacian_variance_320','detected_frontal_face_count','largest_detected_face_area_fraction']
    rows=[]
    for group,g in d.groupby('group',sort=True):
        r={'group':group,'n_images':len(g),'frontal_face_detection_percent':100*g.frontal_face_detected.mean()}
        for c in cols:
            x=g[c].dropna(); r.update({c+'_n':len(x),c+'_mean':x.mean(),c+'_median':x.median(),c+'_q25':x.quantile(.25),c+'_q75':x.quantile(.75)})
        rows.append(r)
    out=pd.DataFrame(rows); out.to_csv(a.output_dir/'caers_visual_by_group_recomputed.csv',index=False)
    print(out[['group','n_images','frontal_face_detection_percent','gray_mean_mean','gray_std_mean','laplacian_variance_320_median','largest_detected_face_area_fraction_mean','width_median','height_median']].to_string(index=False))
if __name__=='__main__': main()
