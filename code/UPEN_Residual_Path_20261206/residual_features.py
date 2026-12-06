import argparse,json,hashlib
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from statistics import fmean
import numpy as np
from scipy.ndimage import map_coordinates,distance_transform_edt
from scipy.optimize import linear_sum_assignment
from chase_inputs import Chase,IDS
from ridge_core import fov_from_image
from photometry_core import controls
HERE=Path(__file__).parent
def features(rgb,f,ref,both,route,width,cache):
    g,margin=cache
    p=np.asarray(route,np.float64); i=np.arange(len(p))
    t=p[np.minimum(i+2,len(p)-1)]-p[np.maximum(i-2,0)]
    norms=np.linalg.norm(t,axis=1); assert (norms>0).all()
    n=np.stack([-t[:,1],t[:,0]],axis=1)/norms[:,None]
    def sample(a,offset,order=1):return map_coordinates(a,(p+n*offset).T,order=order,mode='nearest')
    contrast=.5*(sample(g,width+3)+sample(g,-width-3))-sample(g,0)
    # Detect a distinct off-axis annotation hit beyond a separating empty pixel.
    field=both.astype('uint8')
    near=np.zeros(len(p),bool)
    for side in (-1,1):
        offsets=np.arange(1,13)
        h=np.array([sample(field,side*v,0).astype(bool) for v in offsets])
        past=np.maximum.accumulate(~h,axis=0)
        # Skip the first 3 px to reduce pixel-grid and centerline effects.
        near |= (h[3:] & past[2:-1]).any(0)
    return dict(width=float(width),contrast_q20=float(np.quantile(contrast,.2)),contrast_med=float(np.median(contrast)),
                flank=float(near.mean()),fov_clearance=float(sample(margin,0).min()))
def audit(dataset,res):
    sr=json.loads((HERE/'photometry_reference.json').read_text())
    data=Chase(dataset,json.loads((HERE/'chase_member_sha256.json').read_text()))
    paths=json.loads((HERE/'chase_paths_frozen.json').read_text())['by_eye']
    rows=[]
    base={ (e['eye'],e['index']):e['connected'] for e in res['events'] if e['method']=='affine_rgb' and e['kind']=='positive'}
    for eye in IDS:
        if not any(e==eye for e,j in base):continue
        rgb=data.image(eye);f=fov_from_image(rgb)
        m=data.masks(eye);both=m[0]&m[1]&f
        g=controls(rgb,f,sr['rgb_reference'],sr['source_median'])['affine_rgb'][:,:,1].astype(np.float32)
        cache=(g,distance_transform_edt(f))
        entries=paths[eye]['positive'];assert all((eye,j) in base for j in range(len(entries)))
        for j,p in enumerate(entries):
            rows.append(dict(eye=eye,index=j,ok=base[eye,j],**features(rgb,f,sr,both,p['path_yx'],p['width'],cache)))
    return rows
def report(rows):
    cols=('width','contrast_q20','contrast_med','flank','fov_clearance'); by=defaultdict(list)
    for r in rows:by[r['eye']].append(r)
    all_eyes=[]
    for e,r in by.items():
        hit=[x for x in r if x['ok']];miss=[x for x in r if not x['ok']]
        if not hit or not miss:continue
        delta={k:float(np.median([x[k] for x in miss])-np.median([x[k] for x in hit])) for k in cols}
        cost=np.abs(np.array([x['width'] for x in miss])[:,None]-np.array([x['width'] for x in hit])[None,:])
        i,j=linear_sum_assignment(np.where(cost<=.5,cost,1e3))
        match=[(miss[a],hit[b]) for a,b in zip(i,j) if cost[a,b]<=.5]
        matched={k:float(np.mean([a[k]-b[k] for a,b in match])) if match else None for k in cols}
        all_eyes.append(dict(eye=e,connected=len(hit),missed=len(miss),delta=delta,matched=matched,n_pairs=len(match)))
    def group(eyes):
        result={}
        for mode in ('delta','matched'):
            out={}
            for k in cols:
                ch=defaultdict(list)
                for x in eyes:
                    v=x[mode][k]
                    if v is not None:ch[x['eye'][6:8]].append(v)
                m=[fmean(vals) for vals in ch.values()]
                out[k]=dict(mean_child_delta=fmean(m) if m else None,negative=sum(v<0 for v in m),positive=sum(v>0 for v in m),n=len(m))
            result[mode]=out
        return result
    disc=[x for x in all_eyes if x['eye'][6:8] in ('01','02')]
    repl=[x for x in all_eyes if x not in disc]
    return dict(total=len(rows),failed=sum(not x['ok'] for x in rows),per_eye=all_eyes,
                discovery=group(disc),replication=group(repl))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ('dataset','results','out'):a.add_argument('--'+n,type=Path,required=True)
    a=a.parse_args();p=a.results
    with ZipFile(p) as z:
        name=next(n for n in ['residual_dev_results.json','blue_proxy_results.json'] if n in z.namelist())
        rows=audit(a.dataset,json.loads(z.read(name)))
    out=report(rows);out['archive_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();out['descriptors']=rows
    with a.out.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!='descriptors'},indent=2))
