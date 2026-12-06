"""Development-only photometry screen, frozen model."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from chase_inputs import Chase,IDS
from evaluate_gap import connected,infer_layout,lattice,FINGERPRINT
from evaluate_threshold import CHECKPOINT_SHA
from evaluate_chase import metric
from freeze_gap_paths import thin
from photometry_core import controls
from blue_proxy import proxy
from ridge_core import fov_from_image,view_scales
DISC=('Image_01L','Image_01R','Image_02L','Image_02R')
MANIFEST='07ea4d2a707aa66f6342d656ed9b2d4a49d510cd948b7258694b165994bd7829'
def ap_fixed(p,gt,f,n=2048):
    b=(p[f]*(n-1)).astype('int32')
    h=np.bincount(b,minlength=n)[::-1]
    pos=np.bincount(b[gt[f]],minlength=n)[::-1]
    return float((pos*np.cumsum(pos)/np.maximum(1,np.cumsum(h))).sum()/max(1,pos.sum()))
def main():
    a=argparse.ArgumentParser()
    for n in ['dataset','checkpoint','extensions','out']:a.add_argument('--'+n,type=Path,required=True)
    a=a.parse_args()
    here=Path(__file__).parent
    read=lambda n:json.loads((here/n).read_text())
    source=read('source_reference.json')
    validate=(here/'chase_paths_frozen.json').read_bytes()
    assert hashlib.sha256(validate).hexdigest()==MANIFEST
    paths=json.loads(validate)['by_eye']
    anchors={r['eye']:r['pixels']['high_050'] for r in read('prior_chase_pixels.json')}
    ds=Chase(a.dataset,read('chase_member_sha256.json'))
    with a.checkpoint.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==CHECKPOINT_SHA
    import torch
    from torch.nn import functional as F
    from importlib.metadata import version
    from input_contract import STACK,MODEL
    import mamba_ssm,causal_conv1d
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>6*2**30
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
    model=UPEN_mamba(**MODEL).cuda().eval().requires_grad_(False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FINGERPRINT
    model.load_state_dict(ck['model'],strict=True);del ck
    def predict(x):
        x=torch.from_numpy(x).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            y=model(x)[0]
        return y[:,0].float().sigmoid().cpu().numpy()
    def resize_rgb(img,shape,aa):
        x=torch.from_numpy(img.copy()).permute(2,0,1)[None].float()
        out=F.interpolate(x,shape,mode='bilinear',align_corners=False,antialias=aa)
        return out[0].permute(1,2,0).round().clamp(0,255).to(torch.uint8).contiguous().numpy()
    def infer(rgb,s,mode='resized',aa=True):
        ori=rgb.shape[:2]; shape=tuple(round(x*s) for x in ori)
        if shape!=ori:
            rgb=resize_rgb(rgb,shape,aa)
            if mode=='roundtrip':rgb=resize_rgb(rgb,ori,False)
        actual=rgb.shape[:2]
        m=infer_layout(rgb,(0,0),predict)['hann']
        if m.shape!=ori:
            m=F.interpolate(torch.from_numpy(m)[None,None],ori,mode='bilinear',align_corners=False)[0,0].numpy()
        assert m.shape==ori and np.isfinite(m).all() and 0<=m.min()<=m.max()<=1
        return m,[*actual],len(lattice(actual[0],0))*len(lattice(actual[1],0))
    prior=read('ridge_anchors.json'); qp=read('photometry_reference.json'); reference=read('rgb_discovery_anchors.json')
    rows=[];events=[]
    print('PREFLIGHT PASS | frozen model | 28 development eyes',flush=True)
    for eye in IDS:
        start=time.monotonic()
        rgb=ds.image(eye);f=fov_from_image(rgb);truth=[t&f for t in ds.masks(eye)]
        short=float(view_scales(f,source)[0])
        img=controls(rgb,f,qp['rgb_reference'],qp['source_median'])['affine_rgb']
        jobs=dict(short_aa=infer(rgb,short),affine_rgb=infer(img,short))
        opts={m:v[0] for m,v in jobs.items()}
        with (a.out/(eye+'_maps.npz')).open('xb') as ff:
            np.savez_compressed(ff,affine_rgb=opts['affine_rgb'].astype(np.float16))
        vals={}
        st=paths[eye];assert len(st['positive']) and len(st['negative'])
        for method,p in opts.items():
            p=np.clip(p,0,1);mask=(p>.5)&f
            sc=thin(mask)
            width=float(np.median(2*distance_transform_edt(mask)[sc])) if sc.any() else None
            out=dict(pixels={f'observer{i+1}':dict(**metric(mask,t,f),ap_2048=ap_fixed(p,t,f)) for i,t in enumerate(truth)},median_skeleton_2edt_px=width)
            for kind in ('positive','negative'):
                cc=[connected(mask,f,z['path_yx']) for z in st[kind]]
                out[kind+'_connected']=sum(cc)
                events.extend(dict(eye=eye,method=method,kind=kind,index=i,connected=v) for i,v in enumerate(cc))
            vals[method]=out
        if eye in DISC:
            for ob in ('observer1','observer2'):
                for q in ('dice','precision','recall','ap_2048'):
                    assert abs(vals['short_aa']['pixels'][ob][q]-prior[eye]['short']['pixels'][ob][q])<=.0002
            assert vals['affine_rgb']['positive_connected']==reference[eye]
        r=dict(eye=eye,view_scale=short,geometry={m:dict(shape=x[1],tiles=x[2]) for m,x in jobs.items()},
               minutes=(time.monotonic()-start)/60,positive_total=len(st['positive']),negative_total=len(st['negative']),modes=vals)
        rows.append(r)
        print(eye, 'RGB baseline', vals['affine_rgb']['positive_connected'], '/',len(st['positive']),flush=True)
    observers=('observer1','observer2')
    summary={}
    for m in opts:
        summary[m]={ob:{k:float(np.mean([r['modes'][m]['pixels'][ob][k] for r in rows])) for k in ('dice','precision','recall','ap_2048')} for ob in observers}
        for k in ('positive_connected','negative_connected'):
            summary[m][k]=sum(r['modes'][m][k] for r in rows)
    r=dict(stage='development replication',n_eyes=28,children=14,training=False,official_test_images=0,stare_used=False,pinned_epoch=19,
           checkpoint_sha256=CHECKPOINT_SHA,manifest_sha256=MANIFEST,pair_layout='phase00 all policies',threshold=.5,
           gpu=torch.cuda.get_device_name(0),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
           source=source,per_eye=rows,events=events,summary=summary)
    with (a.out/'residual_dev_results.json').open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(dict(summary=summary),indent=2),flush=True)
    print('COMPLETE | frozen development replication | no test data',flush=True)
if __name__=='__main__':main()
