"""Collect CAER-S dataset diagnostics and compare standalone and integrated blink measurements.
Read existing validation records and datasets; write diagnostics to a separate output directory.
Run in the original project's Python environment. No model training.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys, zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

CLASSES = ('Anger', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise')
IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.bmp'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_csv(path,rows,fields=None):
    rows=list(rows)
    if fields is None:
        if not rows: raise ValueError('No rows and no field names: '+str(path))
        fields=list(rows[0])
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def find_unique(root, filename):
    hits=sorted(p for p in root.rglob(filename) if p.is_file())
    if len(hits)!=1: raise RuntimeError(f'Expected one {filename} below {root}; found {hits}')
    return hits[0]

def caer(root, results, out, expected_full=20992, expected_subset=13942):
    test=root/'test' if (root/'test').is_dir() else root
    full={}
    for cls in CLASSES:
        folder=test/cls
        if not folder.is_dir(): raise FileNotFoundError(folder)
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                rel=p.relative_to(test).as_posix(); full[rel]=cls
    subset={}
    with results.open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            rel=PurePosixPath(row['relative_path'].replace('\\','/')).as_posix()
            if rel in subset: raise ValueError('Duplicate benchmark path: '+rel)
            subset[rel]=row['dataset_label']
    if len(full)!=expected_full or len(subset)!=expected_subset:
        raise ValueError(f'Population mismatch: complete={len(full)}, evaluated={len(subset)}; expected {expected_full}, {expected_subset}. Do not silently change the protocol.')
    missing=set(subset)-set(full)
    if missing: raise ValueError(f'{len(missing)} evaluated paths absent from the test folder: {sorted(missing)[:5]}')
    for rel,cls in subset.items():
        if full[rel]!=cls: raise ValueError(f'Class mismatch: {rel}, {cls}, {full[rel]}')
    full_counts=Counter(full.values()); sub_counts=Counter(subset.values()); excluded=len(full)-len(subset)
    rows=[]
    for cls in CLASSES:
        n=full_counts[cls]; a=sub_counts[cls]; e=n-a
        rows.append(dict(class_name=cls,full_count=n,evaluated_count=a,excluded_count=e,coverage_percent=100*a/n if n else None,full_share_percent=100*n/len(full),evaluated_share_percent=100*a/len(subset),excluded_share_percent=100*e/excluded if excluded else None))
    write_csv(out/'caers_class_coverage.csv',rows)
    write_csv(out/'caers_test_manifest.csv',(dict(relative_path=p,reference_class=c,included_in_original_benchmark=p in subset) for p,c in sorted(full.items())))
    info=dict(full_count=len(full),evaluated_count=len(subset),excluded_count=excluded,benchmark_csv_sha256=sha(results),note='Class coverage only; visual-condition bias requires additional image-level assessment.')
    box_file=test.parent/'test.txt'
    if box_file.is_file():info['original_box_file_sha256']=sha(box_file);info['original_box_file_bytes']=box_file.stat().st_size
    write_json(out/'caers_evidence_summary.json',info)
    return info

def load_evaluator(path, project):
    src=project/'src'
    if src.is_dir():sys.path.insert(0,str(src))
    spec=importlib.util.spec_from_file_location('original_mpeblink_evaluator_for_diagnostics',path)
    if spec is None or spec.loader is None:raise ImportError(path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def compare_blink(project, dataset, evaluator, old_results, out):
    import numpy as np
    import pandas as pd
    import cv2
    # Abort before expensive inference if dataset or archived records are wrong.
    dataset=dataset.parent if dataset.name=='test' else dataset
    split=dataset/'test'
    videos=sorted((p for p in split.iterdir() if p.is_dir()),key=lambda p:int(p.name))
    if len(videos)!=212:raise ValueError(f'Expected 212 test videos; got {len(videos)}')
    missing=[str(p) for p in videos if not (p/'video.mp4').is_file() or not (p/'annotation_WFLW.json').is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} test directories lack video.mp4 or annotation_WFLW.json; e.g. {missing[:3]}')
    old_bench=pd.read_csv(old_results/'mpeblink_test_sequence_results.csv',dtype={'person_id':str})
    old_bench=old_bench.set_index(['video_id','person_id']).sort_index()
    files=sorted((old_results/'component_execution').glob('eye_openness_blink_component_results_part*.csv'))
    if not files: raise FileNotFoundError('Archived component-execution CSV parts not found')
    old=pd.concat((pd.read_csv(p,dtype={'person_id':str},low_memory=False) for p in files),ignore_index=True)
    if len(old)!=596209 or old.duplicated(['video_id','person_id','frame_index']).any():raise ValueError('Unexpected archived integrated population or duplicate keys')
    if int(old['mean_openness'].notna().sum())!=389366:raise ValueError('Unexpected archived integrated availability count')
    if len(old_bench)!=687 or int(old_bench['predicted_blinks'].sum())!=5984:raise ValueError('Unexpected original benchmark sequence counts')
    module=load_evaluator(evaluator,project)
    module.DATASET_ROOT=dataset
    threshold=module.SELECTED_THRESHOLD;minimum=module.SELECTED_MIN_CLOSED_FRAMES
    if threshold!=0.22 or minimum!=3:raise ValueError('Evaluator settings differ from the reported settings')
    # Only extract records. Never invoke run_final_test(), which replaces original results.
    records,stats=module.extract_split('test')
    metrics,sequence_rows=module.evaluate_records(records,threshold,minimum,module.EVENT_IOU_THRESHOLD)
    replay=pd.DataFrame(sequence_rows).set_index(['video_id','person_id']).sort_index()
    if not replay.index.equals(old_bench.index):raise ValueError('Rerun sequence keys differ from original benchmark')
    count_fields=['gt_blinks','predicted_blinks','true_positive','false_positive','false_negative']
    seq_same=bool((replay[count_fields]==old_bench[count_fields]).to_numpy().all())
    write_csv(out/'blink_rerun_sequence_counts.csv',replay.reset_index().to_dict('records'))
    old_groups=old.groupby(['video_id','person_id'],sort=False)
    frame_rows=[];event_rows=[];trace_rows=[];seq_rows=[];frame_diffs={}
    total_available=0
    for r in records:
        k=(r['video_id'],r['person_id']);g=old_groups.get_group(k).sort_values('frame_index')
        a=np.asarray(r['openness'],dtype=float);b=g['mean_openness'].to_numpy(dtype=float)
        if len(a)!=len(b) or not np.array_equal(g['frame_index'].to_numpy(),np.arange(len(a))):raise ValueError(f'Frame keys differ in {k}')
        va=np.isfinite(a);vb=np.isfinite(b);total_available+=int(va.sum())
        mismatched=va!=vb
        value_difference=va&vb&(~np.isclose(a,b,atol=1e-6,rtol=1e-6))
        for idx in np.flatnonzero(mismatched|value_difference):
            fr=dict(video_id=k[0],person_id=k[1],frame_index=int(idx),rerun_available=bool(va[idx]),integrated_available=bool(vb[idx]),rerun_openness=float(a[idx]) if va[idx] else '',archived_integrated_openness=float(b[idx]) if vb[idx] else '',availability_diff=bool(mismatched[idx]))
            frame_rows.append(fr)
            if mismatched[idx]:frame_diffs.setdefault((k[0],int(idx)),[]).append(k[1])
        ea=set(map(tuple,module.build_events(a,threshold,minimum,r['fps'])));eb=set(map(tuple,module.build_events(b,threshold,minimum,r['fps'])))
        for event in sorted(ea-eb):event_rows.append(dict(video_id=k[0],person_id=k[1],path='standalone_rerun_only',start_frame=event[0],end_frame=event[1]))
        for event in sorted(eb-ea):event_rows.append(dict(video_id=k[0],person_id=k[1],path='archived_integrated_replay_only',start_frame=event[0],end_frame=event[1]))
        seq_rows.append(dict(video_id=k[0],person_id=k[1],standalone_available=int(va.sum()),integrated_available=int(vb.sum()),standalone_only=int((va&~vb).sum()),integrated_only=int((vb&~va).sum()),both_available_different_value=int(value_difference.sum()),standalone_rerun_events=len(ea),archived_integrated_replayed_events=len(eb),archived_standalone_events=int(old_bench.loc[k,'predicted_blinks'])))
    write_csv(out/'blink_frame_differences.csv',frame_rows,['video_id','person_id','frame_index','rerun_available','integrated_available','rerun_openness','archived_integrated_openness','availability_diff'])
    write_csv(out/'blink_event_interval_differences.csv',event_rows,['video_id','person_id','path','start_frame','end_frame'])
    write_csv(out/'blink_sequence_availability_comparison.csv',seq_rows)
    # Controlled paired check on each availability mismatch. Both calls use the
    # exact same decoded frame and the archived, valid reference boxes.
    model_path=module.Models.resolve(module.Models.Face.MediaPipe.Landmarks.face_landmarker)
    landmarker=module.FaceLandmarks(model_path=model_path,num_faces=1); eye=module.EyeOpenness()
    try:
        old_by_video={int(v): g for v,g in old.groupby('video_id',sort=False) if int(v) in {k[0] for k in frame_diffs}}
        for vid in sorted({k[0] for k in frame_diffs}):
            capture=cv2.VideoCapture(str(split/str(vid)/'video.mp4'))
            if not capture.isOpened():raise RuntimeError(f'Could not open video {vid}')
            try:
                indices=sorted(f for v,f in frame_diffs if v==vid);idxset=set(indices); last=max(indices)
                for i in range(last+1):
                    ok,frame=capture.read()
                    if not ok:raise RuntimeError(f'Could not decode video {vid} frame {i}')
                    if i not in idxset:continue
                    g=old_by_video[vid];g=g[g['frame_index']==i]
                    valid={}
                    for _,row in g.iterrows():
                        box=np.asarray([row['bbox_x1'],row['bbox_y1'],row['bbox_x2'],row['bbox_y2']],dtype=float)
                        if np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1]:valid[str(row['person_id'])]=box
                    for person in frame_diffs[(vid,i)]:
                        if person not in valid:
                            trace_rows.append(dict(video_id=vid,person_id=person,frame_index=i,other_valid_boxes=len(valid),without_neighbors_available='',with_neighbors_available='',without_neighbors_openness='',with_neighbors_openness='',status='NO_VALID_ARCHIVED_BOX'));continue
                        box=valid[person];others=[b for p,b in valid.items() if p!=person]
                        def measure(use_neighbors):
                            points=landmarker.predict_face(frame,box,other_boxes=others) if use_neighbors else landmarker.predict_face(frame,box)
                            if points is None:return None
                            value=eye.predict(points,image_size=(frame.shape[1],frame.shape[0])).get('mean_openness')
                            return float(value) if value is not None and math.isfinite(value) else None
                        a=measure(False);b=measure(True)
                        trace_rows.append(dict(video_id=vid,person_id=person,frame_index=i,other_valid_boxes=len(others),without_neighbors_available=a is not None,with_neighbors_available=b is not None,without_neighbors_openness=a if a is not None else '',with_neighbors_openness=b if b is not None else '',status='PAIRED_RERUN'))
            finally:capture.release()
    finally:landmarker.close()
    write_csv(out/'blink_neighbor_controlled_trace.csv',trace_rows,['video_id','person_id','frame_index','other_valid_boxes','without_neighbors_available','with_neighbors_available','without_neighbors_openness','with_neighbors_openness','status'])
    n_standalone=sum(r['standalone_only'] for r in seq_rows);n_integrated=sum(r['integrated_only'] for r in seq_rows)
    report=dict(original_benchmark_available=389567,rerun_available=total_available,original_integrated_available=389366,standalone_only=n_standalone,integrated_only=n_integrated,net_availability_difference=n_standalone-n_integrated,rerun_sequence_counts_match_original=seq_same,original_benchmark_events=5984,rerun_benchmark_events=sum(r['standalone_rerun_events'] for r in seq_rows),replayed_integrated_events=sum(r['archived_integrated_replayed_events'] for r in seq_rows),integrated_only_event_intervals=sum(r['path']=='archived_integrated_replay_only' for r in event_rows),standalone_only_event_intervals=sum(r['path']=='standalone_rerun_only' for r in event_rows),controlled_trace_rows=len(trace_rows),neighbor_rejection_count=sum(r['without_neighbors_available'] is True and r['with_neighbors_available'] is False for r in trace_rows),evaluator_sha256=sha(evaluator),model_sha256=sha(model_path),archived_benchmark_csv_sha256=sha(old_results/'mpeblink_test_sequence_results.csv'),archived_integrated_csv_hashes={p.name:sha(p) for p in files},warning='A new rerun is not the historical frame log. If aggregate and per-sequence counts fail to reproduce, do not attribute historical differences to this run. The paired control isolates only the supplied other_boxes setting for the rerun.')
    write_json(out/'blink_evidence_summary.json',report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--caer-root',type=Path)
    p.add_argument('--caer-results',type=Path)
    p.add_argument('--blink-root',type=Path)
    p.add_argument('--blink-evaluator',type=Path)
    p.add_argument('--blink-results',type=Path)
    p.add_argument('--out',type=Path,default=Path('supplementary_diagnostics'))
    p.add_argument('--only',choices=['caer','blink','both'],default='both')
    a=p.parse_args(); project=a.project.resolve();out=a.out.resolve()
    if out.exists():raise FileExistsError(f'Output directory already exists: {out}. Use a new output directory.')
    out.mkdir(parents=True)
    try:
        if a.only in ('caer','both'):
            ca=a.caer_root or project.parent/'datasets'/'CAER-S';cr=a.caer_results or find_unique(project,'caers_emotion_results.csv');print(json.dumps(caer(ca,cr,out),indent=2))
        if a.only in ('blink','both'):
            br=a.blink_root or project.parent/'datasets'/'MPEBlink2'/'mpeblink2.0';be=a.blink_evaluator or find_unique(project,'mpeblink_blink_eval.py');old=a.blink_results or find_unique(project,'mpeblink_test_sequence_results.csv').parent;print(json.dumps(compare_blink(project,br,be,old,out),indent=2))
    finally:
        # Archive only generated numeric evidence; original media remain private.
        if any(out.iterdir()):
            with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
                for f in sorted(out.iterdir()):
                    if f.is_file():z.write(f,f.name)
    print('Evidence archive:',out.with_suffix('.zip'))
if __name__=='__main__':main()
