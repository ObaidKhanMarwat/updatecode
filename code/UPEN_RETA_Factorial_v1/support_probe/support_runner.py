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
THRESHOLDS=(.50,.45,.40,.30,.20,.10)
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
def threshold_table(p,f,y,routes,negative):
    rows=[]
    for t in THRESHOLDS:
        mask=(p>t)&f
        m=masked_metrics(mask.astype(np.float32),y,f,routes)
        m['negative_decisions']=[connected(mask,f,z) for z in negative]
        rows.append(m)
    for u,v in zip(rows,rows[1:]):
        assert all(not a or b for k in ('decisions','negative_decisions') for a,b in zip(u[k],v[k]))
    return rows

def synth():
    f=np.ones((32,32),bool)
    y=np.zeros_like(f); y[14,5:25]=True
    p=y.astype('float32')*.8; p[14,12:16]=.37
    path=[[[14,x] for x in range(5,25)]]
    r=threshold_table(p,f,y,path,[])
    assert [a['connected'] for a in r]==[0,0,0,1,1,1]

def summary(rows):
    results=[]
    for j,t in enumerate(THRESHOLDS):
        pos=neg=0
        vals={v:[] for v in ('native','resized')}
        for row in rows:
            n,b=row['native'][j],row['resized'][j]
            n0,b0=row['native'][0],row['resized'][0]
            pos+=sum((x or y) and not (x0 or y0) for x,y,x0,y0 in
                     zip(n['decisions'],b['decisions'],n0['decisions'],b0['decisions']))
            neg+=sum((x or y) and not (x0 or y0) for x,y,x0,y0 in
                     zip(n['negative_decisions'],b['negative_decisions'],n0['negative_decisions'],b0['negative_decisions']))
            for name,u,u0 in [('native',n,n0),('resized',b,b0)]:
                vals[name].append(dict(**{k:u[k] for k in ('dice','precision','recall','connected')},
                    new_checked_joins=sum(x and not x0 for x,x0 in zip(u['negative_decisions'],u0['negative_decisions']))))
        results.append(dict(threshold=t,recovered_of_398_in_either=pos,new_checked_joins_in_either=neg,
                            **{a:{**{k:statistics.fmean(v[k] for v in l) for k in ('dice','precision','recall')},
                            **{k:sum(v[k] for v in l) for k in ('connected','new_checked_joins')}} for a,l in vals.items()}))
    assert results[0]['recovered_of_398_in_either']==0
    return results

def execute(args,data,photo,source):
    synth()
    here=Path(__file__).parent
    negatives=json.loads((here/'negative_paths.json').read_text())
    anchors=json.loads((here/'anchor_paths.json').read_text())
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
            bad=negatives[eye]
            assert not any(connected(y,f,q) for q in bad)
            n,_=inference(adj,1.)
            b,_=inference(adj,scale)
            table_n=threshold_table(n,f,y,paths,bad)
            table_b=threshold_table(b,f,y,paths,bad)
            assert table_n[0]['decisions']==anchors[eye]['native_rgb'], f'Anchor changed on {eye} native'
            assert table_b[0]['decisions']==anchors[eye]['resized_rgb'], f'Anchor changed on {eye} resized'
            row=dict(eye=eye,n=len(paths),native=table_n,resized=table_b,seconds=time.monotonic()-start)
            rows.append(row)
            log.write(json.dumps(row)+'\n');log.flush()
            print(eye,'anchors match',flush=True)
    assert sum(not(x or y) for r in rows for x,y in zip(r['native'][0]['decisions'],r['resized'][0]['decisions']))==398
    results=summary(rows)
    payload=dict(scope='RETA development threshold probe, not a tuned method',training=False,official_test_images=0,
        checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,gpu=torch.cuda.get_device_name(0),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,path_count=857,negative_count=288,shared_misses=398,
        thresholds=list(THRESHOLDS),summary=results,per_eye=rows)

    with (args.out/'reta_support_results.json').open('x') as dest:
        json.dump(payload,dest,indent=2,allow_nan=False)
    print('COMPLETE',json.dumps(payload['summary'],indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('bundle','checkpoint','extensions','out'):ap.add_argument('--'+n,type=Path,required=True)
    args=ap.parse_args()
    with ZipFile(args.bundle) as z:
        data,photo,source=load(z)
    execute(args,data,photo,source)
if __name__=='__main__':
    main()
