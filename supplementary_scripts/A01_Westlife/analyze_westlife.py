"""Compare saved Westlife tracks with ECCV reference trajectories."""
from pathlib import Path
import argparse,xml.etree.ElementTree as ET,json
import pandas as pd,numpy as np
BASE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tracks',type=Path,default=BASE/'westlife_component_records.csv');p.add_argument('--xml',type=Path,default=BASE/'Westlife_gt.xml');p.add_argument('--output',type=Path,default=BASE);p.add_argument('--video',type=Path,help='Optional local original video for annotated frame review.');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
r=ET.parse(a.xml).getroot();gt={};ids=set()
for tr in r.findall('Trajectory'):
    ident=tr.attrib['obj_id'];ids.add(ident)
    for f in tr.findall('Frame'):
        v=f.attrib;x,y,w,h=[float(v[k]) for k in ('x','y','width','height')];gt.setdefault(int(v['frame_no']),[]).append((ident,[x,y,x+w,y+h]))
tracks=pd.read_csv(a.tracks);tracks=tracks[tracks.sequence.eq('Westlife')];cols=['box_x1','box_y1','box_x2','box_y2'];tracks=tracks[tracks[cols].notna().all(axis=1)]
def iou(b,c):
    z=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]));u=(b[2]-b[0])*(b[3]-b[1])+(c[2]-c[0])*(c[3]-c[1])-z;return z/u if u>0 else 0.
rows=[];details=[]
for f in (1,100,700):
    ref=gt.get(f,[]);g=tracks[tracks.frame_number.eq(f)];vals=[]
    for q in g.itertuples():
        b=[getattr(q,c) for c in cols];best=max((iou(b,c) for _,c in ref),default=0.);vals.append(best);details.append(dict(frame=f,track_id=q.track_id,x1=b[0],y1=b[1],x2=b[2],y2=b[3],max_reference_iou=best))
    rows.append(dict(frame=f,reference_boxes=len(ref),tracked_boxes=len(g),boxes_below_iou_0_50=sum(v<.5 for v in vals),maximum_iou=max(vals,default=0)))
summary=dict(video_frames=int(r.attrib['end_frame']),reference_trajectories=len(ids),reference_observations=sum(map(len,gt.values())),frames_with_reference=len(gt),frames_without_reference=int(r.attrib['end_frame'])-len(gt),frames=rows)
(a.output/'westlife_summary.json').write_text(json.dumps(summary,indent=2));pd.DataFrame(details).to_csv(a.output/'westlife_selected_track_ious.csv',index=False);print(json.dumps(summary,indent=2))
if a.video:
    import cv2
    cap=cv2.VideoCapture(str(a.video));assert cap.isOpened()
    for f in (1,100,700):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f-1);ok,im=cap.read();assert ok
        for ident,b in gt.get(f,[]):
            x,y,X,Y=map(round,b);cv2.rectangle(im,(x,y),(X,Y),(0,255,255),3);cv2.putText(im,'GT '+str(ident),(x,max(y-7,15)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
        for q in tracks[tracks.frame_number.eq(f)].itertuples():
            x,y,X,Y=map(round,[getattr(q,c) for c in cols]);cv2.rectangle(im,(x,y),(X,Y),(0,255,0),2)
        cv2.imwrite(str(a.output/f'local_review_frame_{f:04d}.png'),im)
    cap.release()
