"""Keyed comparison of original benchmark and integrated measurements."""
from pathlib import Path
import pandas as pd,numpy as np,json
B=Path(__file__).resolve().parent
fields=[('physiotrack_openness', 'mouth_openness'), ('physiotrack_mouth_movement', 'mouth_movement'), ('physiotrack_mouth_velocity', 'mouth_velocity')]
key=['actor','trial','frame'];x=pd.read_csv(B/'felt_ravdess_mouth_movement_velocity_per_frame_comparison_input.csv.gz',usecols=key+[a for a,b in fields],float_precision='round_trip');y=pd.read_csv(B/'mouth_movement_velocity_component_results_comparison_input.csv.gz',usecols=key+[b for a,b in fields],float_precision='round_trip');assert len(x)==len(y)==158286 and not x.duplicated(key).any() and not y.duplicated(key).any()
j=x.merge(y,on=key,validate='one_to_one');assert len(j)==len(x);res={}
for a,b in fields:
    u=j[a].to_numpy();v=j[b].to_numpy();assert np.isfinite(u).all() and np.isfinite(v).all();d=np.abs(u-v);res[b]={'matched':len(j),'exactly_equal':int((d==0).sum()),'maximum_absolute_difference':float(d.max()),'within_tolerance':int((d<=1e-12).sum())};assert np.all(d<=1e-12)
(B/'comparison_summary.json').write_text(json.dumps({'matched_records':len(j),'absolute_tolerance':1e-12,'outputs':res},indent=2));print(json.dumps(res,indent=2))
