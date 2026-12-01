"""Measure CAER-S image characteristics by evaluation-subset membership."""
from pathlib import Path
from datetime import datetime
import argparse, hashlib, io, json, urllib.request, zipfile, subprocess
import cv2
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
EXPECTED = '27e61a923ae0c4715cb207333a02459b2e62d554a12e5710b54485eea369a258'
REPO = 'ndkhanh360/CAER'
DRIVE_ID = '1eEpjAmLrz9f9_SqZh5qCPsScHikg91V4'

def digest(b):
    return hashlib.sha256(b).hexdigest()

def get(url):
    req = urllib.request.Request(url, headers={'User-Agent':'CAER-S-reproducibility-audit','Accept':'*/*'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()

def provenance(root):
    local = (root/'test.txt').read_bytes()
    result = {'repository': 'https://github.com/'+REPO, 'local_sha256':digest(local),
              'local_bytes':len(local), 'matches_previous_evidence':digest(local)==EXPECTED,
              'published_download_url':'https://drive.google.com/file/d/'+DRIVE_ID+'/view',
              'verified_immutable_readme':False, 'download_matches_local':None, 'errors':[]}
    if not result['matches_previous_evidence']:
        raise ValueError('Local test.txt no longer matches the previous evidence. Stop and check dataset version.')
    try:
        data=json.loads(get('https://api.github.com/repos/'+REPO+'/commits/master'))
        sha=data['sha']; result['commit']=sha; result['commit_date']=data['commit']['committer']['date']
    except Exception as exc:
        result['errors'].append('GitHub API: '+str(exc))
        try:
            sha=subprocess.check_output(['git','ls-remote','https://github.com/'+REPO+'.git','refs/heads/master'],timeout=20,text=True).split()[0]
            result['commit']=sha
        except Exception as e:
            result['errors'].append('git ls-remote: '+str(e)); sha=None
    if sha:
        result['commit_url']='https://github.com/'+REPO+'/commit/'+sha
        result['readme_url']='https://github.com/'+REPO+'/blob/'+sha+'/README.md'
        try:
            readme=get('https://raw.githubusercontent.com/'+REPO+'/'+sha+'/README.md')
            result['verified_immutable_readme']=DRIVE_ID.encode() in readme and b'test.txt' in readme
            result['readme_sha256']=digest(readme)
        except Exception as exc: result['errors'].append('Pinned README: '+str(exc))
    # If the public download is accessible, compare exact bytes. HTML/login pages are not evidence.
    try:
        remote=get('https://drive.google.com/uc?export=download&id='+DRIVE_ID)
        if remote.lstrip().lower().startswith((b'<!doctype html',b'<html')):
            raise ValueError('Google Drive returned HTML rather than the detector-result file')
        result['download_bytes']=len(remote); result['download_sha256']=digest(remote)
        result['download_matches_local']=remote==local
    except Exception as exc: result['errors'].append('Google Drive: '+str(exc))
    return result

def load_manifest(path):
    df=pd.read_csv(path)
    if df.relative_path.duplicated().any() or len(df)!=20992: raise ValueError('Unexpected manifest population')
    flags=df.included_in_original_benchmark.astype(str).str.lower().map({'true':True,'false':False})
    if flags.isna().any() or int(flags.sum())!=13942: raise ValueError('Unexpected included population')
    df['group']=np.where(flags,'included','excluded')
    return df

def measure(path, detector):
    gray=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None: raise ValueError('Cannot decode image: '+str(path))
    h,w=gray.shape
    # Use a common long-edge resolution for the image-level sharpness and detector proxy.
    scale=320/max(h,w)
    standardized=cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    boxes=detector.detectMultiScale(cv2.equalizeHist(standardized),scaleFactor=1.2,minNeighbors=5,minSize=(24,24))
    largest=max((int(bw)*int(bh) for x,y,bw,bh in boxes),default=0)
    return dict(width=w,height=h,gray_mean=float(gray.mean()),gray_std=float(gray.std()),
                laplacian_variance_320=float(cv2.Laplacian(standardized,cv2.CV_64F).var()),
                frontal_face_detected=int(len(boxes)>0),detected_frontal_face_count=len(boxes),
                largest_detected_face_area_fraction=largest/standardized.size if len(boxes) else np.nan)

def summarize(df, keys):
    rows=[]
    for k,g in df.groupby(keys,sort=True):
        k=k if isinstance(k,tuple) else (k,)
        row=dict(zip(keys,k)); row['n_images']=len(g)
        row['frontal_face_detection_percent']=100*g.frontal_face_detected.mean()
        for c in ['width','height','gray_mean','gray_std','laplacian_variance_320','detected_frontal_face_count','largest_detected_face_area_fraction']:
            x=g[c].dropna(); row[c+'_n']=len(x)
            for name,fn in [('mean',lambda v:v.mean()),('median',lambda v:v.median()),('q25',lambda v:v.quantile(.25)),('q75',lambda v:v.quantile(.75))]:
                row[c+'_'+name]=fn(x) if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_root',type=Path)
    parser.add_argument('--manifest',type=Path,default=BASE/'caers_test_manifest.csv')
    parser.add_argument('--output',type=Path,default=BASE/'image_measurements')
    args=parser.parse_args()
    manifest=load_manifest(args.manifest)
    p=provenance(args.dataset_root)
    print(json.dumps(p,indent=2),flush=True)
    cascade_path=Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'
    detector=cv2.CascadeClassifier(str(cascade_path))
    if detector.empty(): raise RuntimeError('OpenCV frontal face cascade not available')
    p['opencv_version']=cv2.__version__; p['cascade_sha256']=digest(cascade_path.read_bytes())
    p['visual_protocol']='Whole-image grayscale mean/std and Laplacian variance after resize to 320 pixels long edge; native resolution; identical OpenCV frontal-face cascade applied independently to both groups. Detector outputs are proxies, not ground truth for face presence, pose, or occlusion. Area statistics conditional on a detected frontal face.'
    rows=[]; errors=[]
    for i,r in enumerate(manifest.itertuples(index=False),1):
        try: rows.append(dict(relative_path=r.relative_path,reference_class=r.reference_class,group=r.group,**measure(args.dataset_root/'test'/r.relative_path,detector)))
        except Exception as exc: errors.append(dict(relative_path=r.relative_path,group=r.group,error=str(exc)))
        if i%1000==0 or i==len(manifest): print(f'Processed CAER-S image {i}/{len(manifest)}',flush=True)
    df=pd.DataFrame(rows)
    p['processed_images']=len(df);p['failed_images']=len(errors)
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    df.to_csv(out/'caers_visual_per_image.csv',index=False)
    pd.DataFrame(errors,columns=['relative_path','group','error']).to_csv(out/'caers_visual_errors.csv',index=False)
    if len(df):
        summary=summarize(df,['group']);summary.to_csv(out/'caers_visual_by_group.csv',index=False)
        summarize(df,['reference_class','group']).to_csv(out/'caers_visual_by_class.csv',index=False)
        print(summary.to_string(index=False))
    (out/'caers_source_and_protocol.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    print('Results:',out,flush=True)

if __name__=='__main__': main()
