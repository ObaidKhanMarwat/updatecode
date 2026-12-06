"""Prepare a new development-only geometric control bank; no new inference.
Every negative is an integer translation of its paired positive path, with
reference vessel pixels near each endpoint but no reference connection in
the same evaluation corridor. Raw local green contrast must additionally match within one 8-bit intensity level. This is candidate-bank preparation only.
"""
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter
from blind_fusion import thin
from factorial import load,connected,dig
import hashlib
zpath=Path('UPEN_RETA_Development_Factorial.bin')
assert hashlib.sha256(zpath.read_bytes()).hexdigest()=='84fd21cdd0850ab2366621b9cfc0de06b4a7bafdd2f4f0a35311a54a17960ee0'
with ZipFile(zpath) as z:data,_,_=load(z)
shared=json.loads(Path('shared_miss_audit.json').read_text())['cases']
missing={(r['eye'],r['j']) for r in shared if r['shared_miss']}
bank={}
for eye,img,f,y,paths in data:
    truth=y&f
    sk=np.argwhere(thin(truth))
    bd=distance_transform_edt(f)
    near=distance_transform_edt(~truth)
    rng=np.random.default_rng(61012)
    coords=sk[rng.permutation(len(sk))]
    g=img[:,:,1].astype(float)
    contrast=gaussian_filter(g*f,4)/np.maximum(gaussian_filter(f.astype(float),4),1e-8)-g
    mids=[]
    rows=[]
    for j,original in enumerate(paths):
        if (eye,j) not in missing:continue
        p=np.array(original);offs=p-p[0]
        a=coords+offs.min(0);b=coords+offs.max(0)
        valid=(a>=5).all(1)&(b<1019).all(1)&(np.linalg.norm(coords-p[0],axis=1)>=40)
        cand=coords[valid];end=cand+offs[-1];mid=cand+offs[len(offs)//2]
        keep=(near[tuple(end.T)]<=2)&(near[tuple(mid.T)]>=2)&(bd[tuple(mid.T)]>=10)
        target=float(np.quantile(contrast[p[:,0],p[:,1]],.25))
        pp=cand[keep,None,:]+offs[None,:,:]
        trial=np.quantile(contrast[pp[:,:,0],pp[:,:,1]],.25,axis=1)
        cd=abs(trial-target)
        order=[k for k in np.argsort(cd,kind='stable') if cd[k]<=1.]
        for k in order:
            c=cand[keep][k];m=mid[keep][k]
            if any(np.linalg.norm(m-k)<24 for k in mids):continue
            q=c+offs
            if not f[q[:,0],q[:,1]].all() or connected(truth,f,q):continue
            assert np.array_equal(np.diff(p,axis=0),np.diff(q,axis=0))
            rows.append({'positive_index':j,'negative_corridor':q.tolist(),'abs_green_q25_difference':float(cd[k])})
            mids.append(m)
            break
    bank[eye]=rows
    print(eye,len(rows),flush=True)
s=dict(scope='RETA development only; planned new control; no prediction or classifier accessed at candidate selection',
   provenance='Shared-miss membership used to choose positive paths; negatives selected using geometry, raw local green contrast, FOV, and references',
   shared_misses=len(missing),pairs=sum(map(len,bank.values())),bank=bank)
with open('support_probe/new_equal_geometry_contrast_corridors.json','x') as f:json.dump(s,f,indent=2)
print('FROZEN',s['pairs'],flush=True)
