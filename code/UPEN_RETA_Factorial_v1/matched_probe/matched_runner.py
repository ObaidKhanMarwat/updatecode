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
from scipy.ndimage import label
N8=np.ones((3,3),np.uint8)
def pair_path_maps(path,p,q,f):
    pth=np.asarray(path)
    (top,bot),(left,right)=[(max(0,a-3),min(n,b+4)) for a,b,n in zip(pth.min(0),pth.max(0),p.shape)]
    rr,cc=np.ogrid[top:bot,left:right]
    d2=(rr[...,None]-pth[:,0])**2+(cc[...,None]-pth[:,1])**2
    roi=np.s_[top:bot,left:right]
    local=f[roi]&(d2.min(2)<=9)
    one,two=d2[...,0]<=4,d2[...,-1]<=4
    def measure(prob):
        data=prob[roi]
        def test(t):
            lab,_=label((data>t)&local,N8)
            return bool((set(lab[one])&set(lab[two]))-{0})
        old=test(.5)
        lo=0.;hi=1.
        if not test(0.):
            return 0.,old,[False]*len(THRESHOLDS)
        for _ in range(12):
            t=(lo+hi)/2
            if test(t): lo=t
            else: hi=t
        return lo,old,[test(t) for t in THRESHOLDS]
    return {'native':measure(p),'resized':measure(q)}

def summarize(rows):
    report={}
    for arm in ('native','resized','either'):
        def getter(v,k):
            if arm!='either':return v[k][arm]
            a,b=v[k]['native'],v[k]['resized']
            return max(a[0],b[0]),a[1] or b[1],[x or y for x,y in zip(a[2],b[2])]
        pair=[(getter(v,'positive'),getter(v,'negative')) for eye in rows for v in eye['pairs']]
        qualified=[(a,b) for a,b in pair if not(a[1] or b[1])]
        dif=[a[0]-b[0] for a,b in qualified]
        table=[{'threshold':t,'positive_connected':sum(a[2][i] for a,b in qualified),
            'negative_connected':sum(b[2][i] for a,b in qualified)} for i,t in enumerate(THRESHOLDS)]
        report[arm]=dict(pairs=len(pair),negative_already_at_050=sum(b[1] for a,b in pair),
            both_disconnected_at_050=len(dif),positive_higher=sum(x>1/4096 for x in dif),
            negative_higher=sum(x< -1/4096 for x in dif),tied=sum(abs(x)<=1/4096 for x in dif),
            median_support_margin=float(np.median(dif)) if dif else None,table=table)
    return report

def synth():
    f=np.ones((40,40),bool);p=np.zeros(f.shape,np.float32)
    path=[[15,x] for x in range(5,32)]
    p[15,5:32]=.9;p[15,14:19]=.37
    out=pair_path_maps(path,p,p,f)['native']
    assert .3697 < out[0] < .3701 and not out[1] and out[2]==[False,False,False,True,True,True]
    assert pair_path_maps(path,p*0,p*0,f)['native'][0]==0.
    assert pair_path_maps(path,p+.22,p+.22,f)['native'][1]
    row=dict(pairs=[dict(positive=pair_path_maps(path,p,p,f),negative=pair_path_maps(path,p*0,p*0,f))])
    res=summarize([row])
    assert res['either']['positive_higher']==1 and res['either']['table'][3]['positive_connected']==1
    json.dumps(res,allow_nan=False)
    print('SYNTHETIC PASS | matched support, exact cutoffs, JSON',flush=True)

def execute(args,data,photo,source):
    synth()
    here=Path(__file__).parent
    bank=json.loads((here/'new_equal_geometry_corridors.json').read_text())['bank']
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(bank)==12 and sum(map(len,bank.values()))==398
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
            for key,arr in [('native_rgb',n),('resized_rgb',b)]:
                assert [connected((arr>.5)&f,f,path) for path in paths]==anchors[eye][key]
            pairs=[]
            for v in bank[eye]:
                idx=v['positive_index']
                a,q=paths[idx],v['negative_corridor']
                assert np.array_equal(np.diff(a,axis=0),np.diff(q,axis=0))
                assert not connected(y,f,q)
                pos=pair_path_maps(a,n,b,f)
                neg=pair_path_maps(q,n,b,f)
                assert not(pos['native'][1] or pos['resized'][1])
                pairs.append({'positive_index':idx,'positive':pos,'negative':neg})
            row={'eye':eye,'pairs':pairs,'seconds':time.monotonic()-start}
            rows.append(row)
            log.write(json.dumps(row)+'\n');log.flush()
            print(eye,len(pairs),'geometry pairs | anchors match',flush=True)
    results=summarize(rows)
    assert all(v['pairs']==398 for v in results.values())
    payload=dict(scope='RETA development geometry-matched reference audit; no method or threshold selected',training=False,official_test_images=0,
        checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,gpu=torch.cuda.get_device_name(0),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,thresholds=list(THRESHOLDS),summary=results,per_eye=rows)

    with (args.out/'reta_matched_support.json').open('x') as dest:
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
