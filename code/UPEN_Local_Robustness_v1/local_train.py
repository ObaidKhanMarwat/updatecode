from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,json,math,time
from statistics import fmean
import numpy as np
from source_bank import load,sha,TRAIN,DEV,RAW,BEST,FP
from freeze_gap_paths import candidates
from local_edit import choose
from evaluate_gap import connected
from footprint import tiled
from stress import perturb,normalize
STEPS=64
ARM=('aug_only','absolute_path','paired_path')
def fix_data(archive,ref):
    with ZipFile(archive) as z:data={i:load(z,i) for i in TRAIN+DEV}
    fit={}
    for i in TRAIN:
        rgb,y,f=data[i];ys=y&f;p=candidates(ys,f)
        ids,edits=choose(rgb,y,f,p,(.50,))
        fit[i]=(ys,f,[rgb,edits['target0.50'],edits['placebo0.50']],
                [np.array(p[j]['path_yx']) for j in ids])
    return data,fit
def plans(fit):
    r=np.random.default_rng(4901); out=[]
    eyes=list(TRAIN)
    for k in range(STEPS):
        a=[]
        for i in r.choice(eyes,size=2,replace=False):
            y,f,im,paths=fit[i];p=paths[int(r.integers(len(paths)))]
            center=p[10]; origin=np.clip(center-96+r.integers(-35,36,size=2),0,np.array(y.shape)-192)
            loc=p-origin
            assert (loc>=0).all() and (loc<192).all()
            a.append((int(i),origin.tolist(),loc.tolist(),0))
        out.append(a)
    return out
def main():
    a=argparse.ArgumentParser()
    for n in ('archive','checkpoint','extensions','out'):a.add_argument('--'+n,type=Path,required=True)
    a=a.parse_args()
    assert sha(a.archive)==RAW and sha(a.checkpoint)==BEST
    here=Path(__file__).parent;load_json=lambda n:json.loads((here/n).read_text())
    ref=load_json('photometry_reference.json')
    data,fit=fix_data(a.archive,ref)
    schedule=plans(fit)
    path_obj=load_json('drive_gap_manifest.json')['paths']
    neg_obj=load_json('threshold_manifest.json')['negative_pairs']
    dev_edits={}
    pos={}
    read_ids={x["eye"]:x["eligible"] for x in load_json("intervention_results.json")["rows"]}
    for i in DEV:
        rgb,y,f=data[i]
        ids,z=choose(rgb,y,f,path_obj[str(i)])
        assert ids==read_ids[i]
        dev_edits[i]={'clear':rgb,**z}
        pos[i]=[np.array(path_obj[str(i)][j]['path_yx']) for j in ids]
    neg={i:[np.asarray(x['path_yx']) for x in neg_obj[str(i)]] for i in DEV}
    assert sum(map(len,pos.values()))==70
    import torch
    import torch.nn.functional as F
    from importlib.metadata import version
    from input_contract import MODEL,STACK
    from upen_compat.UPEN_net_model import UPEN_mamba
    import mamba_ssm,causal_conv1d
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>8*2**30
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    torch.manual_seed(42)
    model=UPEN_mamba(**MODEL).cuda().eval()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FP
    def reset():
        model.load_state_dict(ck['model'],strict=True)
        model.eval().requires_grad_(False)
        for layer in [model.att_fusion3,model.decoder3,model.final_conv]:layer.requires_grad_(True)
        # This architecture computes Q and K but the output uses only V.
        # Leave exactly those four disconnected tensors frozen in every arm.
        dormant=set()
        for leaf in ('conv_q','conv_k'):
            layer=getattr(model.decoder3.conv_block1.pe_block,leaf)
            layer.requires_grad_(False)
            dormant.update({f'decoder3.conv_block1.pe_block.{leaf}.weight',
                            f'decoder3.conv_block1.pe_block.{leaf}.bias'})
        assert dormant <= dict(model.named_parameters()).keys()
        return [p for p in model.parameters() if p.requires_grad]
    def ct(x):return torch.from_numpy(np.stack(x,axis=0)).permute(0,3,1,2).cuda().float()/255
    def masks(x):return torch.from_numpy(np.stack(x,axis=0)).cuda().float()
    def seg(logits,y,f):
        p=logits.sigmoid()
        b=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*f).sum()/f.sum()
        return b+1-(2*(p*y*f).sum()+1e-6)/((p*f).sum()+(y*f).sum()+1e-6)
    def probe(p,coords):
        index=torch.arange(len(coords),device='cuda')[:,None]
        val=p.sigmoid()[index,coords[:,:,0],coords[:,:,1]]
        return -(torch.logsumexp(-12*val,dim=1)-math.log(val.shape[1]))/12
    def pred(x):
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            return model(ct(x))[0][:,0].float().sigmoid().cpu().numpy()
    rows=[];events=[];training=[]
    def evaluate(name,adjust):
        for i,(rgb,y,f) in sorted(data.items()):
            if i not in DEV:continue
            for view,x in dev_edits[i].items():
                if adjust:x=normalize(x,f,ref)
                p,n=tiled(x,192,pred,4);mask=(p>.5)&f
                tp=int(np.count_nonzero(mask&y));gt=int(np.count_nonzero(y&f));pr=int(mask.sum())
                row=dict(arm=name,eye=i,view=view,dice=2*tp/max(pr+gt,1),precision=tp/max(pr,1),recall=tp/max(gt,1),tiles=n)
                for k,l in [('positive',pos[i]),('negative',neg[i])]:
                    v=[connected(mask,f,q) for q in l]
                    row[k]=sum(v)
                    events.extend(dict(arm=name,eye=i,view=view,kind=k,index=j,connected=s) for j,s in enumerate(v))
                rows.append(row)
        print('DEV COMPLETE',name,flush=True)
    p=reset()
    assert sum(q.numel() for q in p)==604938, 'Unexpected active parameter count.'
    print('PREFLIGHT PASS',{'fit':len(TRAIN),'development':len(DEV),'trainable':sum(q.numel() for q in p),'positive':sum(map(len,pos.values())),'negative':sum(map(len,neg.values()))},flush=True)
    evaluate('frozen_raw',False);evaluate('frozen_rgb',True)
    for name in ARM:
        params=reset();opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-5)
        scaler=torch.amp.GradScaler("cuda",init_scale=1024,growth_interval=10000)
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for step,batch in enumerate(schedule,1):
            clear,stress,placebo,y,f,coords=[],[],[],[],[],[]
            for i,(u,v),path,j in batch:
                ys,fs,ims,_=fit[i]; sl=np.s_[u:u+192,v:v+192]
                clear.append(ims[0][sl]);stress.append(ims[1][sl]);placebo.append(ims[2][sl]);y.append(ys[sl]);f.append(fs[sl]);coords.append(path)
            ys,fs=masks(y),masks(f);loc=torch.tensor(coords,device='cuda')
            with torch.autocast('cuda',dtype=torch.float16):
                p,q,o=model(ct(clear+stress+placebo))[0][:,0].float().chunk(3)
            c,d=probe(o,loc),probe(q,loc)
            l=(seg(p,ys,fs)+seg(q,ys,fs)+seg(o,ys,fs))/3
            absolute=(1-d).mean(); relative=(c.detach()-d).relu().mean()
            if name=='absolute_path':l=l+.20*absolute
            if name=='paired_path':l=l+.10*(absolute+relative)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.unscale_(opt)
            active=[(n,t) for n,t in model.named_parameters() if t.requires_grad]
            missing=[n for n,t in active if t.grad is None]
            nonfinite=[n for n,t in active if t.grad is not None and not torch.isfinite(t.grad).all().item()]
            if not torch.isfinite(l).item() or missing or nonfinite:
                raise RuntimeError(f'gradient guard: arm={name} step={step} loss={l.item()} missing={missing} nonfinite={nonfinite}')
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            if step%16==0 or step==1:
                rec=dict(arm=name,updates=step,loss=l.item(),absolute=absolute.item(),paired=relative.item(),
                         seconds=round(time.monotonic()-start,2),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
                training.append(rec);print('TRAIN',rec,flush=True)
                if step==1:assert rec['peak_allocated_mib']<11000
            if step%32==0:
                state={n:t.detach().cpu() for n,t in model.named_parameters() if t.requires_grad}
                checkpoint=a.out/f'{name}_{step:03}.pt'
                with checkpoint.open('xb') as dst:torch.save(dict(step=step,weights=state,optimizer=opt.state_dict(),arm=name),dst)
        evaluate(name,False)
    names=('frozen_raw','frozen_rgb',*ARM)
    summary={}
    for n in names:
        summary[n]={}
        for group in ('clear','target0.35','placebo0.35','target0.70','placebo0.70'):
            v=[x for x in rows if x['arm']==n and x['view']==group]
            summary[n][group]={**{k:fmean(x[k] for x in v) for k in ('dice','precision','recall')},**{k:sum(x[k] for x in v) for k in ('positive','negative')}}
    m='paired_path';ctrl=[k for k in names if k!=m]
    best=max(ctrl,key=lambda k:(summary[k]['target0.70']['positive'],summary[k]['target0.70']['dice']))
    gain=summary[m]['target0.70']['positive']-summary[best]['target0.70']['positive']
    a=lambda n:{x['eye']:x['positive'] for x in rows if x['arm']==n and x['view']=='target0.70'}
    wins=sum(a(m)[i]>a(best)[i] for i in DEV)
    def joins(n):return {(e['eye'],e['view'],e['index']) for e in events if e['arm']==n and e['kind']=='negative' and e['connected']}
    false=len(joins(m)-joins(best))
    dice={g:summary[m][g]['dice']-max(summary[k][g]['dice'] for k in ctrl) for g in ('clear','target0.70')}
    gate=dict(compared=best,gain=gain,eyes_won=wins,new_joins=false,dice_delta=dice,passed=gain>=3 and wins>=3 and false==0 and min(dice.values())>=-.01)
    out=dict(fit_ids=TRAIN,dev_ids=DEV,updates_per_arm=STEPS,official_test=0,external_images=0,
        schedule_sha256=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
        summary=summary,rows=rows,events=events,training=training,gate=gate)
    with (a.out/'local_robustness_results.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({'summary':summary,'gate':gate},indent=2),flush=True)
if __name__=='__main__':main()
