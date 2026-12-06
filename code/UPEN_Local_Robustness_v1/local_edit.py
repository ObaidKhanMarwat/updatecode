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
def metric(mask,vessel,fov):
    tp=int((mask&vessel&fov).sum())
    fp=int((mask&~vessel&fov).sum())
    fn=int((~mask&vessel&fov).sum())
    return dict(dice=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn),false_positive_pixels=fp, false_negative_pixels=fn)

from footprint import tiled
from source_bank import FP,BEST
MANIFEST=HERE/'drive_gap_manifest.json'
def choose(rgb,y,f,paths,doses=(.35,.70)):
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
    for amp in doses:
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
    def forward(z):
        t=torch.from_numpy(z).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            return model(t)[0][:,0].float().sigmoid().cpu().numpy()
    return tiled(x,192,forward,4)[0]
def main():
    p=argparse.ArgumentParser()
    for n in ('archive','checkpoint','extensions','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    import torch,mamba_ssm,causal_conv1d
    from input_contract import MODEL,STACK
    from importlib.metadata import version
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert sha(a.archive)==RAW and sha(a.checkpoint)==BEST
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve()) for m in (mamba_ssm,causal_conv1d))
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>6*2**30
    m=UPEN_mamba(**MODEL).cuda().eval().requires_grad_(False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FP
    m.load_state_dict(ck['model'],strict=True);del ck
    f=a.archive
    path=json.loads(MANIFEST.read_text())['paths'];rows=[]
    with ZipFile(f) as z:
        for i in DEV:
            rgb,y,ff=load(z,i);routes=path[str(i)]
            ids,edits=choose(rgb,y,ff,routes)
            anchors=json.loads((HERE/'intervention_results.json').read_text())['rows']
            assert ids==next(x['eligible'] for x in anchors if x['eye']==i)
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
    out=dict(scope='frozen U-PEN; four source development eyes; no fit or independent data',torch=torch.__version__,threshold=.5,
       manifest_sha256=sha(MANIFEST),rows=rows,contrast_net_loss_vs_placebo=effect,gate=gate)
    with (a.out/'upen_intervention_results.json').open('x') as f:json.dump(out,f,indent=2)
    print('COMPLETED',sum(len(x['eligible']) for x in rows),effect,gate,flush=True)
if __name__=='__main__':main()
