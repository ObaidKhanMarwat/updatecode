"""DRIVE fit-only controlled pilot; development inference; no official test."""
import argparse,hashlib,json,time
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt
from source_bank import load,sha,TRAIN,DEV,RAW,BEST,FP
from evaluate_gap import connected,infer_layout
from photometry_core import controls
from pair_loss import hard_pair,components
STEPS=32
ARMS=('ordinary','independent','shuffled','matched')
BANK_SHA='657e9bae26995b7c1c36238a061f36771338ec363f7a49bf314277280fa78328'
def prepare(archive,base):
    assert sha(archive)==RAW
    fit_path=base/'fit_bank.json';assert sha(fit_path)==BANK_SHA
    bank=json.loads(fit_path.read_text())
    assert bank['fit']==list(TRAIN) and bank['excluded_dev']==list(DEV)
    with ZipFile(archive) as z:data={i:load(z,i) for i in TRAIN+DEV}
    catalog={}
    for eye in TRAIN:
        rgb,y,f=data[eye];dt=distance_transform_edt(~y)
        def crop(w):
            org=np.clip(w[10]-96,0,np.array(y.shape)-192)
            c=w-org
            assert c.min()>=0 and c.max()<192
            return (org.tolist(),c.tolist())
        items=[]
        for j,r in enumerate(bank['per_eye'][str(eye)]['pairs']):
            p,q=[np.asarray(r[k],int) for k in ('pos','neg')]
            mask=(dt[tuple(q.T)]>=1.5)&f[tuple(q.T)]
            if mask.sum()<4:continue
            assert (y[tuple(p.T)]&f[tuple(p.T)]).all() and (~y[tuple(q[mask].T)]).all()
            items.append(dict(index=j,positive=crop(p),negative=crop(q),active=mask.tolist()))
        catalog[eye]=items
    assert sum(map(len,catalog.values()))==251
    rng=np.random.default_rng(4601);schedule=[]
    # Two distinct source eyes in every update so a swapped opponent is never
    # the originally matched example. Exactly four identical crops each arm.
    for _ in range(STEPS):
        eyes=rng.choice(TRAIN,2,replace=False)
        schedule.append([dict(eye=int(i),**catalog[int(i)][int(rng.integers(len(catalog[int(i)])))]) for i in eyes])
    P=json.loads((base/'drive_gap_manifest.json').read_text())['paths']
    N=json.loads((base/'threshold_manifest.json').read_text())['negative_pairs']
    dev_sites={i:{'positive':[e['path_yx'] for e in P[str(i)]],
                  'negative':[e['path_yx'] for e in N[str(i)]]} for i in DEV}
    assert sum(len(e['positive']) for e in dev_sites.values())==143
    assert sum(len(e['negative']) for e in dev_sites.values())==141
    for i,g in dev_sites.items():
        _,y,f=data[i]
        assert all(connected(y,f,r) for r in g['positive'])
        assert not any(connected(y,f,r) for r in g['negative'])
    return data,schedule,dev_sites
def batch_arrays(data,plan):
    x=[];y=[];f=[];coords=[];valid=[]
    for b in plan:
        rgb,yy,ff=data[b['eye']]
        valid.append(b['active'])
        for a in ('positive','negative'):
            (u,v),q=b[a]
            p=np.s_[u:u+192,v:v+192]
            x.append(rgb[p]);y.append(yy[p]);f.append(ff[p]);coords.append(q)
    return np.stack(x),np.stack(y),np.stack(f),np.asarray(coords),np.asarray(valid)
def run(args,data,schedule,sites):
    import torch
    import torch.nn.functional as F
    from importlib.metadata import version
    from input_contract import MODEL,STACK
    import mamba_ssm,causal_conv1d
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>8*2**30
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(args.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    assert sha(args.checkpoint)==BEST
    torch.manual_seed(42)
    net=UPEN_mamba(**MODEL).cuda().eval()
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FP
    def reset():
        net.load_state_dict(ck['model'],strict=True);net.eval().requires_grad_(False)
        for node in (net.att_fusion3,net.decoder3,net.final_conv):node.requires_grad_(True)
        for n in ('conv_q','conv_k'):getattr(net.decoder3.conv_block1.pe_block,n).requires_grad_(False)
        params=[q for q in net.parameters() if q.requires_grad]
        assert sum(q.numel() for q in params)==604938
        return params
    def device(a):
        return torch.from_numpy(a).cuda()
    def rgb(a):return device(a).permute(0,3,1,2).float()/255
    def seg(p,y,f):
        s=p.sigmoid()
        b=(F.binary_cross_entropy_with_logits(p,y,reduction='none')*f).sum()/f.sum()
        return b+1.-(2*(s*y*f).sum()+1e-6)/((s*f).sum()+(y*f).sum()+1e-6)
    def predict(x):
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            return net(rgb(x))[0][:,0].float().sigmoid().cpu().numpy()
    rows={}; steps=[]
    photo=json.loads(Path(__file__).with_name('photometry_reference.json').read_text())
    def evaluate(arm,adjust=False):
        vals=[]
        for eye in DEV:
            x,y,f=data[eye]
            if adjust:x=controls(x,f,photo['rgb_reference'],photo['source_median'])['affine_rgb']
            p=infer_layout(x,(0,0),predict)['hann']
            mask=(p>.5)&f
            tp=int((mask&y).sum());pr=int(mask.sum());gt=int((y&f).sum())
            row=dict(eye=eye,dice=2*tp/(pr+gt),precision=tp/max(1,pr),recall=tp/gt)
            for k,paths in sites[eye].items():row[k]=[connected(mask,f,s) for s in paths]
            vals.append(row)
        rows[arm]=vals
        print('DEV COMPLETE',arm,sum(sum(r['positive']) for r in vals),sum(sum(r['negative']) for r in vals),flush=True)
    (args.out/'schedule.json').write_text(json.dumps(schedule))
    reset();evaluate('frozen_raw');evaluate('frozen_rgb',True)
    for arm in ARMS:
        params=reset(); opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-5)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024,growth_interval=10000)
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for step,b in enumerate(schedule,1):
            x,y,f,c,valid=batch_arrays(data,b)
            y,f=[device(a).float() for a in (y,f)]
            c,v=device(c),device(valid)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=net(rgb(x))[0][:,0].float()
            sig=seg(logits,y,f)
            sampled=logits[torch.arange(4,device='cuda')[:,None],c[:,:,0],c[:,:,1]]
            pos,neg=sampled[0::2],sampled[1::2]
            aa,bb=components(pos,neg,v)
            if arm=='ordinary':extra=logits.new_zeros(())
            elif arm=='independent':extra=hard_pair(pos,neg,v,'independent')
            elif arm=='shuffled':extra=(.5*F.softplus((.5-aa+bb.roll(1,0))/.5)).mean()
            else:extra=hard_pair(pos,neg,v,'paired')
            loss=sig+.10*extra
            opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(opt)
            assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params) and torch.isfinite(loss).item(),(arm,step)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            peak=torch.cuda.max_memory_allocated()/2**20
            if step==1:assert peak<11000
            row=dict(arm=arm,step=step,loss=loss.item(),seg=sig.item(),aux=extra.item(),
                      margin=(aa-bb).mean().item(),elapsed=round(time.monotonic()-start,3),peak_mib=peak)
            steps.append(row)
            with (args.out/'train_log.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if step in (1,8,16,24,32):print('TRAIN',row,flush=True)
            if step in (16,32):
                w={n:p.detach().cpu() for n,p in net.named_parameters() if p.requires_grad}
                with (args.out/f'{arm}_{step:03}.pt').open('xb') as f:
                    torch.save(dict(arm=arm,step=step,base_checkpoint=BEST,weights=w),f)
        evaluate(arm)
    summary={}
    for a,ls in rows.items():
        summary[a]={k:fmean(r[k] for r in ls) for k in ('dice','precision','recall')}
        for k in ('positive','negative'):summary[a][k]=sum(sum(r[k]) for r in ls)
    rules={}
    for a in ('frozen_raw','frozen_rgb','ordinary','independent','shuffled'):
        A,B=rows['matched'],rows[a]
        rules[a]=dict(extra_paths=summary['matched']['positive']-summary[a]['positive'],
            eyes_won=sum(sum(v['positive'])>sum(w['positive']) for v,w in zip(A,B)),
            new_checked_joins=sum(sum(x and not y for x,y in zip(v['negative'],w['negative'])) for v,w in zip(A,B)),
            precision_loss_pp=100*(summary[a]['precision']-summary['matched']['precision']),
            dice_delta_pp=100*(summary['matched']['dice']-summary[a]['dice']))
    passed=all(r['extra_paths']>=3 and r['eyes_won']>=2 and r['new_checked_joins']==0
               and r['precision_loss_pp']<=1 and r['dice_delta_pp']>=-.5 for r in rules.values())
    payload=dict(fit_ids=TRAIN,development_ids=DEV,checkpoint_sha256=BEST,bank_sha256=BANK_SHA,
        protocol_fingerprint=FP,updates_per_training_arm=STEPS,official_test_images=0,model_training_executed=True,
        rows=rows,summary=summary,training=steps,contrasts=rules,exploratory_gate_pass=passed)
    with (args.out/'drive_hard_pair_results.json').open('x') as f:json.dump(payload,f,indent=2,allow_nan=False)
    print('COMPLETE',json.dumps(dict(summary=summary,contrasts=rules,pass_gate=passed),indent=2),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dry-run',action='store_true')
    for n in ('archive','checkpoint','extensions','out'):ap.add_argument('--'+n,type=Path,required=n=='archive')
    a=ap.parse_args()
    d,s,sites=prepare(a.archive,Path(__file__).parent)
    if a.dry_run:
        for b in s:
            x,y,f,c,v=batch_arrays(d,b)
            assert x.shape==(4,192,192,3) and v.shape==(2,20) and c.shape==(4,20,2)
            assert y.shape==f.shape==(4,192,192)
            for j in range(2):
                assert y[2*j,c[2*j,:,0],c[2*j,:,1]][v[j]].all()
                assert not y[2*j+1,c[2*j+1,:,0],c[2*j+1,:,1]][v[j]].any()
        print('PREFLIGHT PASS | 32 shared batches | 251 eligible | 143 positive, 141 negative development corridors | NO TRAINING')
        return
    assert a.checkpoint and a.extensions and a.out
    run(a,d,s,sites)
if __name__=='__main__':main()
