import pandas as pd, numpy as np, re, xml.etree.ElementTree as ET
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment
from pathlib import Path
import argparse, subprocess
parser=argparse.ArgumentParser(description="Recompute full-video and automatically segmented IDF1 from archived predictions; no model inference.")
parser.add_argument('--videos',required=True,type=Path)
parser.add_argument('--ground-truth',required=True,type=Path)
parser.add_argument('--predictions',required=True,type=Path)
parser.add_argument('--baseline',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
P=args.ground_truth.resolve(); D=args.output.resolve(); D.mkdir(parents=True,exist_ok=True)
pred=pd.read_csv(args.predictions,low_memory=False)
base=pd.read_csv(args.baseline).set_index('Video')
def locate(directory, *names):
    for name in names:
        f=directory/name
        if f.is_file(): return f
    raise FileNotFoundError(f"No matching file in {directory}: {names}")
thresholds=[.20,.25,.30,.35,.40]
rows=[]; segrows=[]; sensitivity=[]; control=[]; sums=defaultdict(lambda:np.zeros(4,dtype=np.int64))
for name, df in pred.groupby('sequence',sort=False):
    gtname={'PussycatDolls':'stickwitu','T-ara':'Tara'}.get(name,name)
    root=ET.parse(locate(P,f'{gtname}_gt.xml',f'{gtname}_gt(1).xml')).getroot(); n=int(root.attrib['end_frame']); gt=defaultdict(list); pr=defaultdict(list)
    for tr in root.findall('Trajectory'):
        i=int(tr.attrib['obj_id'])
        for f in tr.findall('Frame'):
            a=f.attrib;x,y,w,h=(float(a[k]) for k in ['x','y','width','height']); gt[int(a['frame_no'])].append((i,x,y,x+w,y+h))
    for r in df[df.status=='TRACKED'].itertuples(index=False):pr[int(r.frame_number)].append((int(r.track_id),r.box_x1,r.box_y1,r.box_x2,r.box_y2))
    video=locate(args.videos, f'{name}.mp4', f'{name}.mov', f'{name}(1).mov')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-threads','2','-i',str(video.resolve()),'-an','-filter_threads','1','-vf',f"scale=320:-2:flags=area,select='gte(scene,0)',metadata=print:key=lavfi.scene_score:file={name}_scores.txt",'-f','null','-'],cwd=D,check=True)
    raw=(D/f'{name}_scores.txt').read_text(); scores=np.array([float(x) for x in re.findall(r'lavfi.scene_score=([\d.]+)',raw)]); idx=np.array([int(x) for x in re.findall(r'frame:(\d+)',raw)])
    assert len(scores)==n and np.array_equal(idx,np.arange(n)) and df.frame_number.nunique()==n and df.frame_number.min()==1 and df.frame_number.max()==n
    counts=np.zeros((n,2),dtype=int); pairs=[]
    for f in range(1,n+1):
        g=np.array(gt[f],dtype=float).reshape(-1,5); p=np.array(pr[f],dtype=float).reshape(-1,5); counts[f-1]=len(g),len(p)
        assert len(set(g[:,0]))==len(g) and len(set(p[:,0]))==len(p)
        if not len(g) or not len(p): pairs.append([]);continue
        inter=np.maximum(0,np.minimum(g[:,None,3:],p[None,:,3:])-np.maximum(g[:,None,1:3],p[None,:,1:3])).prod(axis=2)
        ga=(g[:,3:]-g[:,1:3]).prod(axis=1);pa=(p[:,3:]-p[:,1:3]).prod(axis=1);iou=inter/(ga[:,None]+pa[None,:]-inter)
        x,y=np.where(iou>=.5); pairs.append(list(zip(g[x,0].astype(int),p[y,0].astype(int))))
    def calc(breaks, record=False):
        bounds=np.r_[0,np.sort(np.unique(breaks)).astype(int),n]; total=np.zeros(3,dtype=int)
        for j,(a,b) in enumerate(zip(bounds[:-1],bounds[1:])):
            g,p=counts[a:b].sum(axis=0); c=Counter(z for pp in pairs[a:b] for z in pp); g_ids=sorted({k[0] for k in c});p_ids=sorted({k[1] for k in c}); mat=np.zeros((len(g_ids),len(p_ids)),dtype=int); gi={v:i for i,v in enumerate(g_ids)};pi={v:i for i,v in enumerate(p_ids)}
            for (x,y),v in c.items():mat[gi[x],pi[y]]=v
            rr,cc=linear_sum_assignment(mat,maximize=True); tp=int(mat[rr,cc].sum()); total += [g,p,tp]
            if record:segrows.append(dict(video=name,shot=j+1,start_frame=int(a+1),end_frame=int(b),GT=int(g),Pred=int(p),IDTP=tp,IDF1_percent=200*tp/(g+p) if g+p else np.nan))
        return total
    def line(label,breaks,record=False):
        g,p,tp=calc(breaks,record); f1=200*tp/(g+p); sums[label]+=np.array([g,p,tp,len(breaks)+1]); return dict(video=name,method=label,segments=len(breaks)+1,GT=g,Pred=p,IDTP=tp,IDFP=p-tp,IDFN=g-tp,IDF1_percent=f1)
    baseline=line('full',[]); assert baseline['GT']==base.loc[name,'GT_objects'] and baseline['Pred']==base.loc[name,'Predictions'] and abs(baseline['IDF1_percent']-base.loc[name,'IDF1_percent'])<0.000051,(name,baseline)
    rows.append(baseline)
    for t in thresholds:
        cuts=np.flatnonzero(scores>=t);cuts=cuts[cuts>0];rows.append(line(f'scene_{t:.2f}',cuts,record=t==.30))
        if t==.30:
            # same count of cuts, cyclic offsets of boundaries. Avoid using any results to select offsets.
            for fraction in np.arange(1,20)/20:
                shift=int(round(n*fraction)); bs=(cuts+shift)%n;bs=bs[bs>0];g,p,tp=calc(bs);control.append(dict(video=name,offset_fraction=fraction,segments=len(bs)+1,GT=g,Pred=p,IDTP=tp,IDF1_percent=200*tp/(g+p)))
            eq=np.rint(np.linspace(0,n,len(cuts)+2)[1:-1]).astype(int);rows.append(line('equal_count',eq))
    print(name, 'baseline',baseline['IDF1_percent'], 'cuts .3', int((scores>=.30).sum()), 'shot .3',[x['IDF1_percent'] for x in rows if x['video']==name and x['method']=='scene_0.30'][0],flush=True)
for label,(g,p,tp,k) in sums.items(): rows.append(dict(video='OVERALL',method=label,segments=k,GT=g,Pred=p,IDTP=tp,IDFP=p-tp,IDFN=g-tp,IDF1_percent=200*tp/(g+p)))
res=pd.DataFrame(rows);res.to_csv(D/'shot_idf1_summary.csv',index=False);pd.DataFrame(segrows).to_csv(D/'shot_idf1_segments.csv',index=False); ctl=pd.DataFrame(control);ctl.to_csv(D/'shifted_boundary_control.csv',index=False)
print(res.pivot(index='video',columns='method',values='IDF1_percent').round(4)); print(res[res.video=='OVERALL'].to_string(index=False)); pooled=ctl.groupby('offset_fraction')[['GT','Pred','IDTP']].sum(); v=200*pooled.IDTP/(pooled.GT+pooled.Pred);print('shift control pooled',v.min(),v.mean(),v.max());print('per video control',ctl.groupby('video').IDF1_percent.agg(['min','mean','max']))
