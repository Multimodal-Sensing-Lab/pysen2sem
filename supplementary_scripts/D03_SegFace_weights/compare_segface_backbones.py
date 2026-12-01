"""Compare SegFace backbone tensors and checkpoint fingerprints on CPU."""
from pathlib import Path
import argparse,json,hashlib,torch
B=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('local',type=Path);p.add_argument('upstream',type=Path,nargs='?');p.add_argument('--output',type=Path,default=B/'segface_backbone_comparison.json');a=p.parse_args()
def meta(path):
 with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
 return {'name':path.name,'bytes':path.stat().st_size,'sha256':h}
def state(path):
 # Only load trusted weight files; use restricted PyTorch weight loading.
 obj=torch.load(path,map_location='cpu',weights_only=True);s=obj['state_dict_backbone'];assert all(torch.is_tensor(v) for v in s.values());return s
x=state(a.local);out={'local':meta(a.local),'local_tensor_count':len(x)}
if a.upstream:
 y=state(a.upstream);common=set(x)&set(y);shape=[k for k in common if x[k].shape!=y[k].shape];dtype=[k for k in common if x[k].dtype!=y[k].dtype];diff=[k for k in common if k not in shape and k not in dtype and not torch.equal(x[k],y[k])];out.update(upstream=meta(a.upstream),upstream_tensor_count=len(y),common_count=len(common),identical_tensors=len(common)-len(set(shape+dtype+diff)),shape_mismatches=shape,dtype_mismatches=dtype,value_mismatches=diff,local_only=sorted(set(x)-set(y)),upstream_only=sorted(set(y)-set(x)))
else:out['tensor_manifest']=[{'key':k,'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in sorted(x.items())]
a.output.write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='tensor_manifest'})
