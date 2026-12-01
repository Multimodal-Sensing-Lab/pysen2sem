from pathlib import Path
from itertools import product
from types import SimpleNamespace
from zipfile import ZipFile
import math, numpy as np, json
import argparse
parser=argparse.ArgumentParser(description='Deterministic gaze geometry test; supply the original gaze.py or a repository ZIP.')
parser.add_argument('source', type=Path)
args=parser.parse_args()
source=args.source
if source.suffix.lower()=='.zip':
    with ZipFile(source) as z:
        names=[n for n in z.namelist() if n.endswith('/src/physiotrack/face/gaze.py')]
        if len(names)!=1: raise ValueError('Expected exactly one src/physiotrack/face/gaze.py')
        code=z.read(names[0])
else:
    code=source.read_bytes()
namespace={}
exec(compile(code,'gaze.py','exec'),namespace)
GazeDescriptor=namespace['GazeDescriptor']
model=GazeDescriptor()
def eye(lm, corners, iris, origin, width, angle, xy, size):
    a=math.radians(angle); u=np.array([math.cos(a),math.sin(a)]); v=np.array([-u[1],u[0]]); origin=np.array(origin)
    pts=[origin, origin+width*u, origin+width*(xy[0]*u+xy[1]*v)]
    for i,q in zip([*corners,iris],pts):lm[i]=SimpleNamespace(x=q[0]/size[0],y=q[1]/size[1])
keys=['right_iris_x','right_iris_y','left_iris_x','left_iris_y','mean_iris_x','mean_iris_y']
errors=[]; n=0
for size,angle,width,xy in product([(640,480),(1280,720),(720,1280)],[-45,-20,0,20,45],[24,48,72],[(.2,-.12),(.5,0),(.8,.15),(.65,-.2)]):
    lm=[SimpleNamespace(x=0.,y=0.) for _ in range(478)]; lxy=(1-xy[0],-xy[1]/2)
    eye(lm,model.RIGHT_CORNERS,model.RIGHT_IRIS,(120,150),width,angle,xy,size)
    eye(lm,model.LEFT_CORNERS,model.LEFT_IRIS,(310,170),width*1.1,angle+10,lxy,size)
    actual=model.predict(lm,size); expected=np.array([*xy,*lxy,(xy[0]+lxy[0])/2,(xy[1]+lxy[1])/2]); err=np.max(np.abs(np.array([actual[k] for k in keys])-expected)); assert err<=1e-12;errors.append(float(err));n+=1
for right,left in [(0,48),(48,0),(0,0)]:
    lm=[SimpleNamespace(x=0.,y=0.) for _ in range(478)];size=(640,480)
    eye(lm,model.RIGHT_CORNERS,model.RIGHT_IRIS,(120,150),right,0,(.5,.1),size);eye(lm,model.LEFT_CORNERS,model.LEFT_IRIS,(310,170),left,10,(.5,-.1),size)
    actual=model.predict(lm,size)
    for side,width in [('right',right),('left',left)]:
        for axis,val in [('x',.5),('y',.1 if side=='right' else -.1)]:
            out=actual[f'{side}_iris_{axis}']; assert out is None if width==0 else abs(out-val)<1e-12
    assert actual['mean_iris_x'] is None and actual['mean_iris_y'] is None
print(json.dumps({'valid_cases':n,'degenerate_cases':3,'maximum_absolute_error':max(errors),'tolerance':1e-12},indent=2))
