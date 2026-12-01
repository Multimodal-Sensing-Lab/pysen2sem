"""Check saved results of the paired blink association intervention."""
from pathlib import Path
import pandas as pd,json
B=Path(__file__).resolve().parent
s=pd.read_csv(B/'blink_sequence_availability_comparison.csv');r=pd.read_csv(B/'blink_rerun_sequence_counts.csv');f=pd.read_csv(B/'blink_frame_differences.csv');t=pd.read_csv(B/'blink_neighbor_controlled_trace.csv');e=pd.read_csv(B/'blink_event_interval_differences.csv');k=['video_id','person_id','frame_index'];assert len(s)==len(r)==687 and len(f)==len(t)==201 and len(f.merge(t,on=k,validate='one_to_one'))==201
assert t.without_neighbors_available.all() and not t.with_neighbors_available.any() and f.rerun_available.all() and not f.integrated_available.any()
keys=['standalone_available','integrated_available','standalone_only','integrated_only','both_available_different_value','standalone_rerun_events','archived_integrated_replayed_events','archived_standalone_events'];sums={k:int(s[k].sum()) for k in keys};assert list(sums.values())==[389567,389366,201,0,0,5984,5979,5984]
intervals={k:int(v) for k,v in e.path.value_counts().items()};assert intervals=={'standalone_rerun_only':6,'archived_integrated_replay_only':1};d=dict(**sums,affected_person_sequences=int(f[['video_id','person_id']].drop_duplicates().shape[0]),paired_neighbor_rejections=int((t.without_neighbors_available&~t.with_neighbors_available).sum()),event_intervals=intervals);assert d['affected_person_sequences']==25 and d['paired_neighbor_rejections']==201
(B/'blink_discrepancy_verification.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
