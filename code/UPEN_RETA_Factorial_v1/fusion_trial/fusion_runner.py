"""Frozen RETA training-split development diagnostic, no fitting."""
import argparse, hashlib, io, json, statistics, time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from evaluate_gap import connected, infer_layout, FINGERPRINT
from photometry_core import controls
from ridge_core import view_scales

SHA='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
ARMS=('native_raw','native_rgb','resized_raw','resized_rgb')
def dig(data):
    return hashlib.sha256(data).hexdigest()

def load(z):
    read=lambda name:json.loads(z.read(name))
    lock=read('locked_subset.json')
    hashes=read('training_subset_metadata.json')
    routes=read('pre_prediction_paths.json')
    allowed=set(lock['allowed'])
    members=z.namelist()
    assert len(members)==len(set(members))
    assert set(n for n in members if n.startswith('images/'))==allowed
    assert len(allowed)==36 and all(n.startswith('images/train/') for n in allowed)
    assert len(lock['selected_ids'])==12 and set(lock['selected_ids'])==set(routes)
    def pixels(n, mode):
        b=z.read(n)
        assert dig(b)==hashes[n]['sha256']
        with Image.open(io.BytesIO(b)) as im:
            return np.array(im.convert(mode))
    data=[]
    for i in lock['selected_ids']:
        x=pixels(f'images/train/img/{i}.jpg','RGB')
        f=pixels(f'images/train/mask/{i}_mask.png','L')>127
        y=pixels(f'images/train/vessel/{i}_vessel.png','L')>127
        assert x.shape==(1024,1024,3) and y.shape==f.shape==x.shape[:2]
        assert f.any() and (y&f).any() and routes[i]
        for path in routes[i]:
            pos=np.array(path)
            assert pos.ndim==2 and pos.shape[1]==2 and 0<=pos.min()<=pos.max()<1024
            assert (y&f)[pos[:,0],pos[:,1]].all()
        data.append((i,x,f,y,routes[i]))
    assert sum(len(r[-1]) for r in data)==857
    return data, read('photometry_reference.json'), read('source_reference.json')

def masked_metrics(p,y,f,paths):
    assert p.shape==y.shape and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    m=(p>.5)&f
    t=int((m&y).sum())
    fp=int((m&~y).sum())
    fn=int((~m&y&f).sum())
    decisions=[connected(m,f,r) for r in paths]
    return dict(dice=2*t/(2*t+fp+fn),precision=t/max(1,t+fp),recall=t/(t+fn),
                tp=t,fp=fp,fn=fn,connected=sum(decisions),decisions=decisions)
def summarize(rows):
    out={}
    for a in ARMS:
        out[a]={k: statistics.fmean(r['arms'][a][k] for r in rows) for k in ('dice','precision','recall')}
        out[a]['connected']=sum(r['arms'][a]['connected'] for r in rows)
        out[a]['mean_eye_path_rate']=statistics.fmean(r['arms'][a]['connected']/r['n'] for r in rows)
    contrasts={}
    rng=np.random.default_rng(20261206)
    ix=rng.integers(0,len(rows),size=(10000,len(rows)))
    for key,vec in {
        'rgb_at_native':[-1,1,0,0], 'rgb_at_resized':[0,0,-1,1],
        'resize_raw':[-1,0,1,0], 'resize_rgb':[0,-1,0,1],
        'rgb_by_resize_interaction':[1,-1,-1,1]}.items():
        contrasts[key]={}
        for m in ('dice','precision','recall','path_rate'):
            v=[sum(c*(r['arms'][a][m] if m!='path_rate' else r['arms'][a]['connected']/r['n']) for a,c in zip(ARMS,vec)) for r in rows]
            contrasts[key][m]={'mean_pp':100*statistics.fmean(v),'descriptive_eye_bootstrap_pp':
                (100*np.quantile(np.array(v)[ix].mean(1),[.025,.975])).tolist(),
                'eyes_positive':sum(float(x)>1e-12 for x in v),'eyes_negative':sum(float(x)<-1e-12 for x in v)}
    return out,contrasts

def execute(args,data,photo,source):
    from blind_fusion import fuse, synthetic
    synthetic()
    base=Path(__file__).parent
    negatives=json.loads((base/'negative_paths.json').read_text())
    anchors=json.loads((base/'anchor_paths.json').read_text())
    assert len(negatives)==12 and sum(map(len,negatives.values()))==288
    import torch
    from torch.nn import functional as F
    from importlib.metadata import version
    from input_contract import MODEL, STACK
    import mamba_ssm, causal_conv1d
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert all(version(k)==v for k,v in STACK.items()),'Kaggle stack changed.'
    assert all(Path(m.__file__).resolve().is_relative_to(args.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>6*2**30,'Need 6 GiB free on the selected T4.'
    with args.checkpoint.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    net=UPEN_mamba(**MODEL).cuda().eval().requires_grad_(False)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FINGERPRINT
    net.load_state_dict(ck['model'],strict=True);del ck
    def predict(a):
        x=torch.from_numpy(a).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            logits=net(x)[0]
        return logits[:,0].float().sigmoid().cpu().numpy()
    def inference(rgb,scale):
        orig=rgb.shape[:2]
        target=tuple(round(s*scale) for s in orig)
        if target!=orig:
            t=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()
            t=F.interpolate(t,target,mode='bilinear',align_corners=False,antialias=True)
            rgb=t[0].permute(1,2,0).round().clamp(0,255).to(torch.uint8).contiguous().numpy()
        p=infer_layout(rgb,(0,0),predict)['hann']
        if target!=orig:
            p=F.interpolate(torch.from_numpy(p)[None,None],orig,mode='bilinear',align_corners=False)[0,0].numpy()
        assert p.min()>=-1e-6 and p.max()<=1+1e-6
        return p.clip(0,1),target
    rows=[]
    print('PREFLIGHT PASS | epoch 19 | 12 RETA public training eyes | inference only',flush=True)
    with (args.out/'per_eye.jsonl').open('x') as log:
        for eye,x,f,y,paths in data:
            start=time.monotonic()
            scale=float(view_scales(f,source)[0])
            adj=controls(x,f,photo['rgb_reference'],photo['source_median'])['affine_rgb']
            n,_=inference(adj,1.)
            b,_=inference(adj,scale)
            bad=negatives[eye]
            assert not any(connected(y,f,r) for r in bad)
            arms={}
            for a,mask in fuse(x,f,n,b).items():
                v=masked_metrics(mask.astype('float32'),y,f,paths)
                if a in ('primary','donor'):
                    k='native_rgb' if a=='primary' else 'resized_rgb'
                    assert v['decisions']==anchors[eye][k], f'Prior anchor changed for {eye} {k}'
                v['negative_decisions']=[connected(mask,f,r) for r in bad]
                v['negative_connected']=sum(v['negative_decisions'])
                v['added_pixels']=int((mask&~((n>.5)&f)).sum())
                arms[a]=v
            for q in (25,50,75):
                assert arms[f'contrast{q}']['added_pixels']==arms[f'confidence{q}']['added_pixels']
            row=dict(eye=eye,scale=scale,n=len(paths),arms=arms,seconds=time.monotonic()-start)
            rows.append(row)
            log.write(json.dumps(row)+'\n');log.flush()
            print(eye,[(a,arms[a]['connected'],round(arms[a]['dice'],4)) for a in ARMS],flush=True)
    summary={}
    for a in rows[0]['arms']:
        vv=[r['arms'][a] for r in rows]
        summary[a]={k:statistics.fmean(v[k] for v in vv) for k in ('dice','precision','recall')}
        for k in ('connected','negative_connected','added_pixels','fp'):
            summary[a][k]=sum(v[k] for v in vv)
        summary[a]['new_checked_joins']=sum(b and not n for r in rows for b,n in zip(
            r['arms'][a]['negative_decisions'],r['arms']['primary']['negative_decisions']))
    p,conf,ref,all_s=[summary[a] for a in ('contrast75','confidence75','primary','centerline_all')]
    wins=sum(r['arms']['contrast75']['connected']>r['arms']['confidence75']['connected'] for r in rows)
    gate=dict(extra_paths_vs_confidence=p['connected']-conf['connected'],
        wins_vs_confidence=wins,extra_paths_vs_primary=p['connected']-ref['connected'],
        no_more_joins_than_controls=p['new_checked_joins']<=min(conf['new_checked_joins'],all_s['new_checked_joins']),
        precision_loss_pp=100*(ref['precision']-p['precision']),
        dice_delta_pp=100*(p['dice']-ref['dice']),
        retains_centerline_paths=p['connected']>=all_s['connected'])
    gate['screen_pass']=bool(gate['extra_paths_vs_confidence']>=4 and wins>=3
        and gate['extra_paths_vs_primary']>=4 and gate['no_more_joins_than_controls']
        and gate['precision_loss_pp']<=1 and gate['dice_delta_pp']>=-.5
        and gate['retains_centerline_paths'])
    payload=dict(scope='RETA development only',training=False,official_test_images=0,
        checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,
        gpu=torch.cuda.get_device_name(0),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        path_count=857,negative_count=288,summary=summary,gate=gate,per_eye=rows)
    with (args.out/'reta_fusion_results.json').open('x') as dest:
        json.dump(payload,dest,indent=2,allow_nan=False)
    print('COMPLETE',json.dumps(dict(summary=summary,gate=gate),indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('bundle','checkpoint','extensions','out'):ap.add_argument('--'+n,type=Path,required=True)
    args=ap.parse_args()
    with ZipFile(args.bundle) as z:
        data,photo,source=load(z)
    execute(args,data,photo,source)
if __name__=='__main__':
    main()
