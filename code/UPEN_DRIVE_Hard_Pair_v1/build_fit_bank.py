"""Natural DRIVE training controls: no baseline inference, no held-out images."""
import hashlib,io,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,distance_transform_edt
from freeze_gap_paths import thin,NEIGHBORS
from evaluate_gap import connected
ARCH=Path('../UPEN_DRIVE_Pilot_Offline_v1/drive_training_archive.bin')
HASH='7101e19598e2b7aacdbd5e6e7575057b9154a4aaec043e0f4e28902bf4e2e209'
FIT=(22,23,24,26,28,30,31,32,33,34,35,36,37,38,39,40)
DEV=(21,25,27,29)
def read(z,eye):
    assert eye in FIT and eye not in DEV
    paths=(f'training/images/{eye}_training.tif',f'training/1st_manual/{eye}_manual1.gif',f'training/mask/{eye}_training_mask.gif')
    arr=[]
    for n,mode in zip(paths,('RGB','L','L')):
        with Image.open(io.BytesIO(z.read(n))) as im:arr.append(np.array(im.convert(mode)))
    return arr[0],arr[1]>127,arr[2]>127
def harvest(y,f,g):
    coords=np.argwhere(thin(y&f))
    space=set(map(tuple,coords))
    links={}
    for a,b in space:
        links[a,b]=[(a+u,b+v) for u,v in NEIGHBORS if (a+u,b+v) in space
          and not (u and v and ((a+u,b) in space or (a,b+v) in space))]
    w=distance_transform_edt(y&f)
    border=distance_transform_edt(f)
    near=distance_transform_edt(~(y&f))
    bg=gaussian_filter(g*f,4)/np.maximum(1e-8,gaussian_filter(f.astype(float),4))
    contrast=bg-g
    cs=[]
    for start in sorted(space):
        if len(links[start])!=2:continue
        for step in links[start]:
            p=[start,step]
            while len(p)<20:
                last=links[p[-1]]
                if len(last)!=2:break
                nxt=last[1] if last[0]==p[-2] else last[0]
                if nxt in p:break
                p.append(nxt)
            if len(p)!=20 or p[-1]<=p[0]:continue
            pp=np.asarray(p);r,c=pp.T
            if border[r,c].min()<18 or np.linalg.norm(pp[-1]-pp[0])<12:continue
            width=2*np.median(w[r,c])
            if width>4.5:continue
            con=float(np.quantile(contrast[r,c],.25))
            if con<2.:continue
            cs.append((con,width,pp))
    floor=float(np.quantile([c for c,w,p in cs],.5))
    used=[];out=[]
    for con,width,path in sorted(cs,key=lambda v:(v[0],v[2][0,0],v[2][0,1])):
        if con>floor:break
        midpoint=path[10]
        if any(np.linalg.norm(midpoint-u)<18 for u in used):continue
        shifts=coords-path[0]
        d=np.linalg.norm(shifts,axis=1)
        o=path-path[0]
        good=(d>=26)&(d<=140)&((coords+o.min(0))>=5).all(1)&((coords+o.max(0))<(np.array(y.shape)-5)).all(1)
        aa=coords[good]
        bb=aa+o[-1];mm=aa+o[10]
        m=(near[tuple(bb.T)]<=2)&(border[tuple(mm.T)]>=15)&(near[tuple(mm.T)]>=1.5)
        aa=aa[m];mm=mm[m]
        if not len(aa):continue
        ids=aa[:,None,:]+o[None,:,:]
        vv=np.quantile(contrast[ids[:,:,0],ids[:,:,1]],.25,axis=1)
        dd=abs(vv-con)
        for k in np.argsort(dd,kind='stable'):
            if dd[k]>1.:break
            if any(np.linalg.norm(mm[k]-u)<18 for u in used):continue
            q=ids[k]
            if not (border[q[:,0],q[:,1]]>=12).all():continue
            if not connected(y,f,path) or connected(y,f,q):continue
            assert np.array_equal(np.diff(q,axis=0),np.diff(path,axis=0))
            out.append(dict(pos=path.tolist(),neg=q.tolist(),pos_contrast=con,neg_contrast=float(vv[k]),measured_width=float(width)))
            used.extend([midpoint,mm[k]])
            break
        if len(out)>=48:break
    return out,len(cs),floor
with ARCH.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
banks={}
with ZipFile(ARCH) as z:
    for eye in FIT:
        rgb,yy,ff=read(z,eye)
        pairs,n,c=harvest(yy,ff,rgb[:,:,1].astype(float))
        banks[str(eye)]=dict(pairs=pairs,count=len(pairs),pos_candidates=n,lower_half_cutoff_green=c)
        print(eye,n,len(pairs),round(c,3),flush=True)
n=sum(r['count'] for r in banks.values());enough=sum(r['count']>=10 for r in banks.values())
res=dict(scope='DRIVE fit images only; reference-defined local controls, not clinical negatives',training=False,
     archive_sha256=HASH,fit=list(FIT),excluded_dev=list(DEV),official_test_images=0,fit_pairs=n,eyes_with_ten=enough,
     gate=bool(n>=160 and enough>=12),contrast_max_diff=1.,per_eye=banks)
with open('fit_bank.json','x') as f:json.dump(res,f,indent=2)
print('COMPLETE',json.dumps({k:v for k,v in res.items() if k!='per_eye'}),flush=True)
