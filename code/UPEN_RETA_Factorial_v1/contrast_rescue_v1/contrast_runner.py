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
def apply_edits(adj,f,recipe):
    a=adj.copy();b=adj.copy()
    seenp=set();seenn=set()
    for r in recipe:
        p=np.asarray(r['positive'],int);q=np.asarray(r['negative'],int)
        d=np.asarray(r['darken'],int)
        assert p.shape==q.shape==(len(d),2) and np.all((d>0)&(d<=20))
        assert (q-p==q[0]-p[0]).all()
        pi,pj=p.T;qi,qj=q.T
        assert f[pi,pj].all() and f[qi,qj].all()
        assert not (set(map(tuple,p))&seenp or set(map(tuple,q))&seenn)
        seenp.update(map(tuple,p));seenn.update(map(tuple,q))
        d=np.minimum(d,np.minimum(adj[pi,pj].min(1),adj[qi,qj].min(1)))
        a[pi,pj]=(adj[pi,pj].astype(int)-d[:,None]).astype(np.uint8)
        b[qi,qj]=(adj[qi,qj].astype(int)-d[:,None]).astype(np.uint8)
    dp=adj.astype(np.int16)-a;dc=adj.astype(np.int16)-b
    assert dp.min()==dc.min()==0
    assert np.array_equal(np.bincount(dp.ravel()),np.bincount(dc.ravel()))
    return a,b,{'edited_pixels_each':int((dp>0).any(axis=2).sum()),'one_channel_intensity_sum':int(dp[:,:,0].sum())}

def summarize_rescue(rows):
    flat=[r for e in rows for r in e['paths']]
    tags=['clean','positive_edit','negative_edit']
    result={k:dict(positive=sum(r[k][0] for r in flat),negative_total=sum(r[k][1] for r in flat),
        new_negative_joins=sum(r[k][1] and not r['clean'][1] for r in flat)) for k in tags}
    result['analysis']={'extra_recoveries_vs_control':result['positive_edit']['positive']-result['negative_edit']['positive'],
       'eyes_favoring_positive_edit':sum(sum(r['positive_edit'][0] for r in e['paths'])>
             sum(r['negative_edit'][0] for r in e['paths']) for e in rows)}
    return result

def execute(args,data,photo,source):
    here=Path(__file__).parent
    bank=json.loads((here/'edit_recipe.json').read_text())
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(bank)==12 and sum(map(len,bank.values()))==76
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
            ap,an,dose=apply_edits(adj,f,bank[eye])
            flags={}
            for k,v in [('clean',adj),('positive_edit',ap),('negative_edit',an)]:
                hit,_=inference(v,1.)
                flags[k]=(hit>.50)&f
            assert [connected(flags['clean'],f,p) for p in paths]==anchors[eye]['native_rgb']
            vals=[]
            for r in bank[eye]:
                j=r['index'];p,q=paths[j],r['negative_corridor']
                assert np.array_equal(np.diff(p,axis=0),np.diff(q,axis=0))
                assert not connected(y,f,q)
                events={k:[connected(v,f,p),connected(v,f,q)] for k,v in flags.items()}
                assert not events['clean'][0]
                vals.append(dict(index=j,**events))
            row=dict(eye=eye,dose=dose,paths=vals,seconds=time.monotonic()-start)
            rows.append(row)
            log.write(json.dumps(row)+'\n');log.flush()
            print(eye,len(vals),'pairs and baseline anchors matched',flush=True)
    assert sum(len(r['paths']) for r in rows)==76
    payload=dict(scope='RETA development contrast intervention; annotated locations, not automatic repair',training=False,
           official_test_images=0,checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,
           gpu=torch.cuda.get_device_name(0),summary=summarize_rescue(rows),per_eye=rows)

    with (args.out/'reta_contrast_rescue.json').open('x') as dest:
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
