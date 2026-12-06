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
from dual import apply
from lw_frozen import initialize,predict as lw_predict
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
    import cv2
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    lw=initialize()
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
    prior=read('ridge_anchors.json'); qp=read('photometry_reference.json'); reference=read('rgb_discovery_anchors.json'); controls_anchor=read('dual_anchors.json')
    rows=[];events=[]
    print('PREFLIGHT PASS | frozen model | 28 development eyes',flush=True)
    for eye in IDS:
        start=time.monotonic()
        rgb=ds.image(eye);f=fov_from_image(rgb);truth=[t&f for t in ds.masks(eye)]
        short=float(view_scales(f,source)[0])
        img=controls(rgb,f,qp['rgb_reference'],qp['source_median'])['affine_rgb']
        changed=img.copy()
        changed[:,:,1]=clahe.apply(np.ascontiguousarray(img[:,:,1]))
        changed[~f]=img[~f]
        jobs={'affine_rgb':infer(img,short),'clahe':infer(changed,short)}
        opts,k=apply(jobs['affine_rgb'][0],jobs['clahe'][0],lw_predict(lw,rgb,f),f)
        vals={}
        st=paths[eye];assert len(st['positive']) and len(st['negative'])
        for method,mask in opts.items():
            sc=thin(mask)
            width=float(np.median(2*distance_transform_edt(mask)[sc])) if sc.any() else None
            out=dict(pixels={f'observer{i+1}':metric(mask,t,f) for i,t in enumerate(truth)},median_skeleton_2edt_px=width)
            for kind in ('positive','negative'):
                cc=[connected(mask,f,z['path_yx']) for z in st[kind]]
                out[kind+'_connected']=sum(cc)
                events.extend(dict(eye=eye,method=method,kind=kind,index=i,connected=v) for i,v in enumerate(cc))
            vals[method]=out
        assert vals['affine_rgb']['positive_connected']==reference[eye]['positive_connected'],eye
        assert vals['affine_rgb']['negative_connected']==reference[eye]['negative_connected'],eye
        for ob in ('observer1','observer2'):
            assert abs(vals['affine_rgb']['pixels'][ob]['dice']-reference[eye]['pixels'][ob]['dice'])<=.0002,eye
        for m,ref in controls_anchor[eye].items():
            assert all(vals[m][j]==ref[j] for j in ('positive_connected','negative_connected')),(eye,m,vals[m],ref)
        r=dict(eye=eye,n_changed=k,view_scale=short,geometry={m:dict(shape=x[1],tiles=x[2]) for m,x in jobs.items()},
               minutes=(time.monotonic()-start)/60,positive_total=len(st['positive']),negative_total=len(st['negative']),modes=vals)
        rows.append(r)
        print(eye, {m:v['positive_connected'] for m,v in vals.items()}, 'matched pixels', k,flush=True)
    observers=('observer1','observer2')
    summary={}
    for m in opts:
        summary[m]={ob:{k:float(np.mean([r['modes'][m]['pixels'][ob][k] for r in rows])) for k in ('dice','precision','recall')} for ob in observers}
        for k in ('positive_connected','negative_connected'):
            summary[m][k]=sum(r['modes'][m][k] for r in rows)
    check=[x for x in rows if x['eye'] not in DISC];candidate='relative_veto';base='upen_centerline'
    ev=lambda m,kind:{(x['eye'],x['index']) for x in events if x['eye'] not in DISC and x['method']==m and x['kind']==kind and x['connected']}
    scores={}
    for m in opts:
        scores[m]={o:{k:float(np.mean([x['modes'][m]['pixels'][o][k] for x in check])) for k in ('dice','precision','recall')} for o in observers}
        scores[m]['positive_connected']=len(ev(m,'positive'))
        scores[m]['new_checked_negative_joins']=len(ev(m,'negative')-ev(base,'negative'))
    def ok(m,b):
        return all(scores[m][o][k]-scores[b][o][k]>=-.01 for o in observers for k in ['dice','precision'])
    other=max((m for m in opts if m!=candidate and ok(m,base) and scores[m]['new_checked_negative_joins']==0),
              key=lambda m:(scores[m]['positive_connected'],sum(scores[m][o]['dice'] for o in observers)))
    wins=sum(sum(x['modes'][candidate]['positive_connected']-x['modes'][other]['positive_connected']
        for x in check if x['eye'][6:8]==f'{i:02d}')>0 for i in range(3,15))
    gain={m:scores[candidate]['positive_connected']-scores[m]['positive_connected'] for m in {base,other}}
    base_wins=sum(sum(x['modes'][candidate]['positive_connected']-x['modes'][base]['positive_connected']
        for x in check if x['eye'][6:8]==f'{i:02d}')>0 for i in range(3,15))
    nfalse=scores[candidate]['new_checked_negative_joins']
    gate=dict(best_control=other,net_positive_gain=gain,children_won=wins,children_won_vs_primary=base_wins,new_checked_joins=nfalse,
              passed=min(gain.values())>=15 and min(wins,base_wins)>=8 and nfalse==0 and ok(candidate,base) and ok(candidate,other))
    r=dict(stage='cross-backbone relative response development',n_eyes=28,children=14,training=False,official_test_images=0,stare_used=False,pinned_epoch=19,
           checkpoint_sha256=CHECKPOINT_SHA,manifest_sha256=MANIFEST,pair_layout='phase00 all policies',threshold=.5,
           gpu=torch.cuda.get_device_name(0),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
           source=source,per_eye=rows,events=events,summary=summary,gate=gate,development_scores=scores)
    with (a.out/'cross_backbone_results.json').open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(dict(summary=summary,gate=gate,development_scores=scores),indent=2),flush=True)
    print('COMPLETE | frozen development replication | no test data',flush=True)
if __name__=='__main__':main()
