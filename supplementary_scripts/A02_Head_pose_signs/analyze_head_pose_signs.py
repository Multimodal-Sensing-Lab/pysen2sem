"""Wrapped signed errors, reference-sign sensitivity and standalone/integrated agreement."""
from pathlib import Path
import pandas as pd,numpy as np,json
B=Path(__file__).resolve().parent
x=pd.read_csv(B/'aflw_head_pose_results.csv',float_precision='round_trip');y=pd.read_csv(B/'head_pose_component_results.csv',float_precision='round_trip');x=x[x.status.eq('ok')].copy();assert len(x)==23407 and x.face_id.is_unique
wrap=lambda d:(d+180)%360-180
rows=[]
for a in ['yaw','pitch','roll']:
    e=wrap(x['pred_'+a]-x['gt_'+a]);flipped=wrap(x['pred_'+a]+x['gt_'+a]);rows.append({'axis':a,'n':len(x),'signed_mean_deg':float(e.mean()),'mae_deg':float(e.abs().mean()),'reversed_reference_sign_mae_deg':float(flipped.abs().mean())})
joined=x.merge(y[y.status.eq('OK')],on=['face_id','filepath'],validate='one_to_one');assert len(joined)==len(x)==len(y[y.status.eq('OK')]);agreement={a:float(np.max(np.abs(joined['pred_'+a]-joined[a]))) for a in ('yaw','pitch','roll')};assert all(v==0 for v in agreement.values())
pd.DataFrame(rows).to_csv(B/'head_pose_sign_summary.csv',index=False);(B/'head_pose_path_agreement.json').write_text(json.dumps({'matched':len(joined),'maximum_absolute_difference_deg':agreement},indent=2));print(pd.DataFrame(rows).to_string(index=False),agreement)
