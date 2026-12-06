"""DRIVE fit-only fit-only frozen hardness audit; no training or development reads."""
import argparse,hashlib,json,time
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt
from source_bank import load,sha,TRAIN,DEV,RAW,BEST,FP
from evaluate_gap import connected,infer_layout
from pair_loss import hard_pair,components
STEPS=32
ARMS=('ordinary','independent','shuffled','matched')
BANK_SHA='657e9bae26995b7c1c36238a061f36771338ec363f7a49bf314277280fa78328'
def prepare(archive,base):
    assert sha(archive)==RAW
    fit_path=base/'fit_bank.json';assert sha(fit_path)==BANK_SHA
    bank=json.loads(fit_path.read_text())
    assert bank['fit']==list(TRAIN) and bank['excluded_dev']==list(DEV)
    with ZipFile(archive) as z:data={i:load(z,i) for i in TRAIN}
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
    return data,catalog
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

def report(rows):
    def count(fn):
        w=[r for r in rows if fn(r)]
        return {'count':len(w),'eyes':len({r['eye'] for r in w})}
    stats=dict(pairs=len(rows),eyes=len({r['eye'] for r in rows}),
        missed_positive=count(lambda r:not r['positive_connected']),
        false_local_join=count(lambda r:r['negative_connected']),
        any_model_error=count(lambda r:not r['positive_connected'] or r['negative_connected']),
        both_errors=count(lambda r:not r['positive_connected'] and r['negative_connected']),
        soft_margin_active=count(lambda r:r['margin']<=.5),
        errors_already_outside_loss_margin=count(lambda r:r['margin']>.5 and (not r['positive_connected'] or r['negative_connected'])),
        median_pair_sensitivity=float(np.median([r['sensitivity_before_weighting'] for r in rows])))
    stats['miss_sampling_feasible']=stats['missed_positive']['count']>=40 and stats['missed_positive']['eyes']>=8
    stats['false_join_sampling_feasible']=stats['false_local_join']['count']>=24 and stats['false_local_join']['eyes']>=8
    return stats
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dry-run',action='store_true')
    for n in ('archive','checkpoint','extensions','out'):ap.add_argument('--'+n,type=Path,required=n=='archive')
    a=ap.parse_args()
    bank,catalog=prepare(a.archive,Path(__file__).parent)
    assert set(bank)==set(TRAIN) and not set(bank)&set(DEV)
    all_pairs=[dict(eye=eye,**pair) for eye,items in catalog.items() for pair in items]
    assert len(all_pairs)==251
    for k in range(0,len(all_pairs),2):
        x,y,f,c,v=batch_arrays(bank,all_pairs[k:k+2])
        assert x.shape==(len(v)*2,192,192,3)
        assert c.shape==(len(v)*2,20,2)
    if a.dry_run:
        dummy=[dict(eye=4,positive_connected=False,negative_connected=False,margin=1.,sensitivity_before_weighting=.2)]
        assert report(dummy)['errors_already_outside_loss_margin']['count']==1
        print('CPU PASS | all 251 fit-only pairs and coordinate checks | no inference or training')
        return
    import torch
    from importlib.metadata import version
    from input_contract import MODEL,STACK
    import mamba_ssm,causal_conv1d
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>6*2**30
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    assert sha(a.checkpoint)==BEST
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
    net=UPEN_mamba(**MODEL).cuda().eval().requires_grad_(False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FP
    net.load_state_dict(ck['model'],strict=True)
    rows=[]
    with (a.out/'per_pair.jsonl').open('x') as log:
        for k in range(0,len(all_pairs),2):
            batch=all_pairs[k:k+2]
            x,y,f,c,valid=batch_arrays(bank,batch)
            pos=torch.from_numpy(c).cuda()
            ctx=torch.from_numpy(x).cuda().permute(0,3,1,2).float()/255
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                logits=net(ctx)[0][:,0].float()
            with torch.inference_mode():
                assert torch.isfinite(logits).all().item()
                val=logits[torch.arange(len(x),device='cuda')[:,None],pos[:,:,0],pos[:,:,1]]
                pp,nn=components(val[0::2],val[1::2],torch.from_numpy(valid).cuda())
                ps=pp.tolist();ns=nn.tolist()
                sens=torch.sigmoid((.5-pp+nn)/.5).tolist()
                masks=(logits.sigmoid()>.5).cpu().numpy()&f
            for j,pair in enumerate(batch):
                u,v=2*j,2*j+1
                row=dict(eye=pair['eye'],index=pair['index'],
                    positive_connected=connected(masks[u],f[u],c[u]),
                    negative_connected=connected(masks[v],f[v],c[v]),
                    positive_support=ps[j],negative_support=ns[j],margin=ps[j]-ns[j],
                    sensitivity_before_weighting=sens[j])
                rows.append(row);log.write(json.dumps(row)+'\n')
            if len(rows)%32==0 or len(rows)==len(all_pairs):print('AUDITED',len(rows),'/',len(all_pairs),flush=True)
    summary=report(rows)
    result=dict(scope='DRIVE fit-only crop audit, no train or development reads',training=False,development_images=0,
       official_test_images=0,fit_ids=TRAIN,checkpoint_sha256=BEST,protocol_fingerprint=FP,bank_sha256=BANK_SHA,
       summary=summary,rows=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    with (a.out/'drive_fit_hardness.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('COMPLETE',json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
