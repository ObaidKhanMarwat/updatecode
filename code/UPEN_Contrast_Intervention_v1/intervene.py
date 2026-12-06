import argparse, sys, json, hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt,zoom
from statistics import fmean
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'UPEN_Source_Adapter_Design_v1'))
from source_bank import load,DEV,RAW,sha
sys.path.insert(0,str(ROOT/'UPEN_Cross_Backbone_Diagnostic_v1'))
from evaluate_gap import connected
from evaluate_chase import metric
from lw_frozen import initialize
MANIFEST=ROOT/'UPEN_Seam_Gap_V1/drive_gap_manifest.json'
def choose(rgb,y,f,paths):
    v=(y&f);bg=distance_transform_edt(~v);edge=distance_transform_edt(f)
    prior=[];sel=[];patches=[]
    for i,p in enumerate(paths):
        arr=np.asarray(p['path_yx'],int)
        c=arr[len(arr)//2];a,b=c
        if edge[a,b]<28 or any(np.linalg.norm(c-q)<45 for q in prior):continue
        step=arr[-1]-arr[0];n=np.array([-step[1],step[0]],float)
        n/=np.linalg.norm(n)
        gy,gx=np.mgrid[-7:8,-7:8]; yy=gy+a;xx=gx+b
        rr=np.sqrt(gy**2+gx**2)
        # Keep the edit local and tapered; increase only pixels belonging to
        # the annotated vessel, leaving surrounding and endpoint pixels intact.
        mid=(rr<6)&v[yy,xx]
        outer=(rr>=6)&(~v[yy,xx])&(rr<=9)
        if mid.sum()<4 or outer.sum()<12:continue
        orig=rgb[yy[mid],xx[mid]].astype(float)
        flank=np.median(rgb[yy[outer],xx[outer],1])
        level=np.clip(flank-orig[:,1],0,26)*np.exp(-np.square(rr[mid]/4.5))
        ok=False
        for side in (-1,1):
            t=np.round(n*14*side).astype(int);yi=yy[mid]+t[0];xi=xx[mid]+t[1]
            if not (bg[yi,xi]>=2.5).all():continue
            cap=np.minimum(255-orig.max(axis=1),255-rgb[yi,xi].max(axis=1).astype(float))
            l=np.minimum(cap,level)
            if (l>=4).sum()<4:continue
            patches.append((yy[mid],xx[mid],yi,xi,l))
            ok=True
            break
        if ok:
            prior.append(c);sel.append(i)
    assert len(sel)>=4
    out={}
    for amp in (.35,.70):
        t=rgb.copy();q=rgb.copy()
        for yy,xx,yi,xi,l in patches:
            v=np.round(amp*l).astype(np.uint8)
            t[yy,xx,:]+=v[:,None];q[yi,xi,:]+=v[:,None]
        dt=t.astype(np.int16)-rgb;dq=q.astype(np.int16)-rgb
        assert int(dt.sum())==int(dq.sum()) and int((dt>0).sum())==int((dq>0).sum())
        out[f'target{amp:.2f}']=t;out[f'placebo{amp:.2f}']=q
    return sel,out
def pred(model,x,f):
    import torch
    iy,ix=np.nonzero(f);t,b,l,r=iy.min(),iy.max()+1,ix.min(),ix.max()+1
    # One fixed preprocessing for every arm; use scipy cubic return alignment.
    im=np.asarray(Image.fromarray(x[t:b,l:r]).resize((512,512),Image.Resampling.BILINEAR)).copy()
    a=torch.from_numpy(im).permute(2,0,1)[None].float()/255
    with torch.inference_mode():
        p=torch.stack([torch.sigmoid(model(a.flip(k))).flip(k) for k in ((),(-1,),(-2,),(-1,-2))]).mean(0)[0,0].numpy()
    out=np.zeros(f.shape,np.float32);out[t:b,l:r]=np.clip(zoom(p,((b-t)/512,(r-l)/512),order=3,mode='reflect'),0,1)
    return out
def main():
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    m=initialize()
    f=ROOT/'UPEN_DRIVE_Pilot_Offline_v1/drive_training_archive.bin'
    assert sha(f)==RAW
    path=json.loads(MANIFEST.read_text())['paths'];rows=[]
    with ZipFile(f) as z:
        for i in DEV:
            rgb,y,ff=load(z,i);routes=path[str(i)]
            ids,edits=choose(rgb,y,ff,routes)
            x={}
            for name,img in {'clean':rgb,**edits}.items():
                p=pred(m,img,ff); mask=(p>.5)&ff
                r=[bool(connected(mask,ff,routes[j]['path_yx'])) for j in ids]
                x[name]=dict(connected=sum(r),decisions=r,pixels=metric(mask,y&ff,ff),
                   changed=int(np.count_nonzero((img!=rgb).any(axis=2))))
            rec=dict(eye=i,eligible=ids,results=x);rows.append(rec)
            print(i,len(ids),{k:v['connected'] for k,v in x.items()},flush=True)
    def change(row,mode):
        x=row['results'];z=x[mode]['decisions'];y=x['clean']['decisions']
        return sum(q and not w for q,w in zip(y,z))-sum(w and not q for q,w in zip(y,z))
    effect={d:[change(row,'target'+d)-change(row,'placebo'+d) for row in rows] for d in ('0.35','0.70')}
    gate=sum(effect['0.70'])>=5 and sum(x>0 for x in effect['0.70'])>=3 and sum(effect['0.70'])>=sum(effect['0.35'])
    out=dict(scope='four source development eyes; no fit or independent data',torch=torch.__version__,threshold=.5,
       manifest_sha256=sha(MANIFEST),rows=rows,contrast_net_loss_vs_placebo=effect,gate=gate)
    with open('intervention_results.json','x') as f:json.dump(out,f,indent=2)
    print('COMPLETED',sum(len(x['eligible']) for x in rows),effect,gate,flush=True)
if __name__=='__main__':main()
