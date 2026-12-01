"""Read serialized checkpoint metadata without executing its pickle."""
from pathlib import Path
import argparse,zipfile,pickletools,json,hashlib
B=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('--output',type=Path,default=B/'yolo_training_metadata.json');a=p.parse_args()
with zipfile.ZipFile(a.checkpoint) as z:
    names=[n for n in z.namelist() if n.endswith('/data.pkl')];assert len(names)==1;ops=list(pickletools.genops(z.read(names[0])))
# Resolve only primitive values and memo references; no pickle execution.
memo={};prev=None;resolved=[]
for op,arg,pos in ops:
    name=op.name
    if name in ('BINPUT','LONG_BINPUT','PUT'):memo[arg]=prev;continue
    if name in ('BINUNICODE','SHORT_BINUNICODE','UNICODE','BININT','BININT1','BININT2','INT','BINFLOAT','FLOAT','LONG','LONG1','LONG4'):prev=arg
    elif name in ('BINGET','LONG_BINGET','GET'):prev=memo.get(arg)
    elif name=='NEWTRUE':prev=True
    elif name=='NEWFALSE':prev=False
    elif name=='NONE':prev=None
    else:prev=None
    resolved.append((name,prev))
i=next(i for i,(_,v) in enumerate(resolved) if v=='train_args');end=next(k for k in range(i+1,len(resolved)) if resolved[k][0]=='SETITEMS');part=resolved[i+1:end];keys=('model','data','epochs','batch','imgsz');out={}
for key in keys:
    for k,(_,v) in enumerate(part[:-1]):
        if v==key:out[key]=part[k+1][1];break
for key in ('version','license'):
    k=next(k for k,(_,v) in enumerate(resolved) if v==key);out[key]=resolved[k+1][1]
assert out['data']=='datasets/widerface.yaml' and out['model']=='yolo11m.pt' and out['epochs']==100 and out['batch']==16 and out['imgsz']==640
with a.checkpoint.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
out.update(checkpoint=a.checkpoint.name,bytes=a.checkpoint.stat().st_size,sha256=h);a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
