import zipfile,orjson,pandas as pd,numpy as np,pathlib,ast
import argparse, tempfile
parser=argparse.ArgumentParser(description="Diagnostic evaluation of stored integrated blink results")
parser.add_argument("annotations_zip",type=pathlib.Path)
parser.add_argument("validation_zip",type=pathlib.Path)
parser.add_argument("output_dir",type=pathlib.Path)
args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
tmp=tempfile.TemporaryDirectory(); root=pathlib.Path(tmp.name)
with zipfile.ZipFile(args.validation_zip) as validation:
 for name in validation.namelist():
  basename=pathlib.PurePosixPath(name).name
  if basename in {"mpeblink_blink_eval.py","mpeblink_test_sequence_results.csv","mpeblink_val_calibration.csv"} or (basename.startswith("eye_openness_blink_component_results_part") and basename.endswith(".csv")):
   (root/basename).write_bytes(validation.read(name))
tree=ast.parse((root/'mpeblink_blink_eval.py').read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['temporal_iou','match_events']],type_ignores=[]),'<benchmark functions>','exec'))
cols=['video_id','person_id','frame_index','fps','landmarks_available','eyes_available','mean_openness','blink_available','blink','blink_duration','status']
df=pd.concat([pd.read_csv(p,usecols=cols) for p in sorted(root.glob('eye_openness_blink_component_results_part*.csv'))],ignore_index=True)
assert not df.duplicated(['video_id','person_id','frame_index']).any()
groups={k:v.sort_values('frame_index') for k,v in df.groupby(['video_id','person_id'],sort=False)}
ref=pd.read_csv(root/'mpeblink_test_sequence_results.csv').set_index(['video_id','person_id']); assert set(groups)==set(ref.index)
rows=[]; evrows=[]; discrepancies=[]; allkeys=set(); outside=0
with zipfile.ZipFile(args.annotations_zip) as z:
 for name in sorted(x for x in z.namelist() if x.endswith('/annotation_WFLW.json')):
  vid=int(name.split('/')[1]); d=orjson.loads(z.read(name)); L=d['length']
  for person,p in d.items():
   if not person.startswith('person'):continue
   key=(vid,person); allkeys.add(key); g=groups[key]; r=ref.loc[key]
   assert len(g)==L==r.frames and np.array_equal(g.frame_index,np.arange(L))
   assert len(p['bbox'])==L
   gt=[(int(e[0]),int(e[1])) for e in p['blink']]; assert len(gt)==r.gt_blinks
   eye=g.eyes_available.to_numpy(); lm=g.landmarks_available.to_numpy(); sig=g.mean_openness.to_numpy(); status=g.status.to_numpy(); fps=float(g.fps.iloc[0]); assert fps==r.fps
   assert np.array_equal(eye,np.isfinite(sig)) and np.array_equal(eye,lm)
   pred=[(int(q.frame_index)-int(round(q.blink_duration*fps)),int(q.frame_index)-1) for q in g[g.blink].itertuples()];
   closed=0; replay=[]
   for i,v in enumerate(sig):
    if not np.isfinite(v):closed=0
    elif v<.22:closed+=1
    else:
     if closed>=3:replay.append((i-closed,i-1))
     closed=0
   if pred!=replay: discrepancies.append((vid,person,len(pred),len(replay)))
   tp,fp,fn,matches=match_events(pred,gt,.5); matched={i for _,i,_ in matches}
   rows.append(dict(video_id=vid,person_id=person,frames=L,gt=len(gt),pred=len(pred),tp=tp,fp=fp,fn=fn,original_pred=int(r.predicted_blinks),original_tp=int(r.true_positive),original_fp=int(r.false_positive),original_fn=int(r.false_negative)))
   for j,(a,b) in enumerate(gt):
    lo=max(a,0); hi=min(b+1,L); full=(lo==a and hi==b+1); outside+=not full
    valid=eye[lo:hi]; st=status[lo:hi]; s=sig[lo:hi]; n=len(valid); nv=int(valid.sum());
    if not full: coverage='out_of_range'
    elif nv==0:coverage='none'
    elif nv==n:coverage='all'
    else:coverage='partial'
    run=longest=0
    for v in s:
     run=run+1 if np.isfinite(v) and v<.22 else 0;longest=max(longest,run)
    evrows.append(dict(video_id=vid,person_id=person,start=a,end=b,length=b-a+1,matched=j in matched,coverage=coverage,available=nv,in_range=n,no_landmarks=int((st=='NO_EYE_OUTPUT').sum()),missing_box=int((st=='MISSING_BOX').sum()),invalid_box=int((st=='INVALID_BOX').sum()),max_closed_run=longest,available_next=bool(eye[b+1]) if 0<=b+1<L else None,any_pred_overlap=any(max(a,x)<=min(b,y) for x,y in pred)))
  if vid%25==0:print('processed',vid,flush=True)
assert allkeys==set(groups)
s=pd.DataFrame(rows); e=pd.DataFrame(evrows);s.to_csv(args.output_dir/'sequence_recomputed.csv',index=False);e.to_csv(args.output_dir/'event_diagnostics.csv',index=False)
print('TOTALS',s.sum(numeric_only=True).to_dict());print('REPLAY DISCREPANCIES',discrepancies[:20],len(discrepancies));print('COVERAGE',pd.crosstab(e.coverage,e.matched).to_string());print('MISS_DETAIL',e[~e.matched].groupby('coverage')[['no_landmarks','missing_box','invalid_box']].agg(['sum',lambda x:(x>0).sum()]).to_string());print('FULL MISSED',e[(~e.matched)&(e.coverage=='all')].groupby(['any_pred_overlap',e.max_closed_run>=3]).size().to_string());print('out of range',outside);print('STATUS',df.status.value_counts().to_dict());print('calibration',pd.read_csv(root/'mpeblink_val_calibration.csv').shape);print('sequence differences',s[s.pred!=s.original_pred].to_string(index=False));print('framecount',sum(s.frames))
