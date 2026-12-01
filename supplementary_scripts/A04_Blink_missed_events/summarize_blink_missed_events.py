"""Summarize event-level diagnostic records and check the reported totals."""
from pathlib import Path
import pandas as pd,json
B=Path(__file__).resolve().parent
s=pd.read_csv(B/'sequence_recomputed.csv');e=pd.read_csv(B/'event_diagnostics.csv');assert len(s)==687 and len(e)==7564
n={k:int(s[k].sum()) for k in ('gt','pred','tp','fp','fn')};m=e[~e.matched];coverage={str(k):int(v) for k,v in m.coverage.value_counts().items()};full=m[m.coverage.eq('all')];result=dict(**n,precision=n['tp']/(n['tp']+n['fp']),recall=n['tp']/(n['tp']+n['fn']),f1=2*n['tp']/(2*n['tp']+n['fp']+n['fn']),missed_coverage=coverage,fully_measured_without_three_closed=int((full.max_closed_run<3).sum()))
assert n=={'gt':7564,'pred':5979,'tp':1938,'fp':4041,'fn':5626};assert coverage=={'all':4154,'partial':784,'none':687,'out_of_range':1};assert result['fully_measured_without_three_closed']==1834
(B/'blink_missed_events_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
