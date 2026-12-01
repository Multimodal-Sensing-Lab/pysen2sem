"""Analytical check of the actual geometric gaze implementation."""
from pathlib import Path
import itertools,math,types,json,numpy as np
BASE=Path(__file__).resolve().parent
ns={}; exec((BASE/'gaze.py').read_bytes(),ns); G=ns['GazeDescriptor']; err=0; count=0
for (W,H),angle,width,(x,y) in itertools.product([(640,480),(1920,1080),(480,640)],[-60,-30,0,30,60],[12,30,75],[(.2,-.2),(.5,0),(.8,.2),(.35,.1)]):
 u=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]); n=np.array([-u[1],u[0]]); pts=[types.SimpleNamespace(x=0.,y=0.) for _ in range(478)]
 for start,inds,iris in [(np.array([W*.3,H*.4]),G.RIGHT_CORNERS,G.RIGHT_IRIS),(np.array([W*.6,H*.4]),G.LEFT_CORNERS,G.LEFT_IRIS)]:
  for idx,xy in [(inds[0],start),(inds[1],start+width*u),(iris,start+width*(x*u+y*n))]:pts[idx]=types.SimpleNamespace(x=xy[0]/W,y=xy[1]/H)
 r=G().predict(pts,(W,H)); e=max(abs(val-(x if key.endswith('_x') else y)) for key,val in r.items());assert e<=1e-12;err=max(err,e);count+=1
for right,left in [(True,False),(False,True),(True,True)]:
 pts=[types.SimpleNamespace(x=0.,y=0.) for _ in range(478)]
 for deg,inds,iris in [(right,G.RIGHT_CORNERS,G.RIGHT_IRIS),(left,G.LEFT_CORNERS,G.LEFT_IRIS)]:
  if not deg: pts[inds[1]]=types.SimpleNamespace(x=.1,y=0.);pts[iris]=types.SimpleNamespace(x=.05,y=0.)
 r=G().predict(pts,(640,480));assert r['mean_iris_x'] is None and r['mean_iris_y'] is None;assert (r['right_iris_x'] is None)==right and (r['left_iris_x'] is None)==left;count+=1
assert count==183
result=dict(valid_cases=180,degenerate_cases=3,maximum_absolute_error=float(err),tolerance=1e-12)
(BASE/'supplementary_geometry_result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
