import hashlib,io,json,math,sys
from pathlib import Path
from zipfile import ZipFile
from statistics import median,fmean
import torch
from runner import prepare,ARMS,STEPS,DEV,TRAIN,BANK_SHA,BEST,FP
p=Path(sys.argv[1]);base=Path.cwd()
ref=base.parent.parent/'UPEN_DRIVE_Pilot_Offline_v1/drive_training_archive.bin'
_,plan,sites=prepare(ref,base)
files=['runner.py','pair_loss.py','fit_bank.json','source_bank.py','footprint.py','ridge_core.py','evaluate_gap.py',
       'photometry_core.py','photometry_reference.json','drive_gap_manifest.json','threshold_manifest.json','PROTOCOL.md']
with ZipFile(p) as z:
    assert z.testzip() is None
    for n in files:assert z.read(n)==(base/n).read_bytes(),n
    assert json.loads(z.read('schedule.json'))==json.loads(json.dumps(plan))
    data=json.loads(z.read('drive_hard_pair_results.json'))
    logs=[json.loads(l) for l in z.read('train_log.jsonl').splitlines()]
    checkpoints={}
    for arm in ARMS:
        b=z.read(f'{arm}_032.pt')
        w=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
        assert w['step']==32 and w['arm']==arm and w['base_checkpoint']==BEST
        assert sum(t.numel() for t in w['weights'].values())==604938
        assert all(torch.isfinite(t).all() for t in w['weights'].values())
        checkpoints[arm]=hashlib.sha256(b).hexdigest()
assert data['checkpoint_sha256']==BEST and data['bank_sha256']==BANK_SHA and data['protocol_fingerprint']==FP
assert data['fit_ids']==list(TRAIN) and data['development_ids']==list(DEV)
assert data['updates_per_training_arm']==32 and data['official_test_images']==0 and data['model_training_executed']
assert logs==data['training'] and len(logs)==128
for i,r in enumerate(logs):
    assert (r['arm'],r['step'])==(ARMS[i//STEPS],i%STEPS+1)
    assert all(math.isfinite(r[k]) for k in ('loss','seg','aux','margin','elapsed','peak_mib'))
    assert r['aux']>=0 and abs(r['loss']-r['seg']-.1*r['aux'])<1e-6
rows=data['rows']; summary={}; events=0
assert set(rows)=={'frozen_raw','frozen_rgb',*ARMS}
for arm,eye_rows in rows.items():
    assert [r['eye'] for r in eye_rows]==list(DEV)
    for r in eye_rows:
        for k in ('positive','negative'):
            assert len(r[k])==len(sites[r['eye']][k]) and all(type(b) is bool for b in r[k])
            events+=len(r[k])
    summary[arm]={**{k:fmean(r[k] for r in eye_rows) for k in ('dice','precision','recall')},
                  **{k:sum(sum(r[k]) for r in eye_rows) for k in ('positive','negative')}}
assert summary==data['summary']
C={}
for arm in ('frozen_raw','frozen_rgb','ordinary','independent','shuffled'):
    comp=rows[arm];a=rows['matched']
    C[arm]=dict(extra_paths=summary['matched']['positive']-summary[arm]['positive'],
      eyes_won=sum(sum(v['positive'])>sum(w['positive']) for v,w in zip(a,comp)),
      new_checked_joins=sum(sum(x and not y for x,y in zip(v['negative'],w['negative'])) for v,w in zip(a,comp)),
      precision_loss_pp=100*(summary[arm]['precision']-summary['matched']['precision']),
      dice_delta_pp=100*(summary['matched']['dice']-summary[arm]['dice']))
assert C==data['contrasts']
gate=all(v['extra_paths']>=3 and v['eyes_won']>=2 and v['new_checked_joins']==0
    and v['precision_loss_pp']<=1 and v['dice_delta_pp']>=-.5 for v in C.values())
assert gate==data['exploratory_gate_pass']
stats={}
for arm in ARMS:
    ss=[v for v in logs if v['arm']==arm]
    stats[arm]=dict(median_weighted_loss_share=median(.1*v['aux']/v['loss'] for v in ss),
     updates_aux_below_1pct_of_total=sum(.1*v['aux']<.01*v['loss'] for v in ss),
     median_aux=median(v['aux'] for v in ss),max_aux=max(v['aux'] for v in ss),
     median_margin=median(v['margin'] for v in ss),
     steps_margin_above_half=sum(v['margin']>.5 for v in ss))
    if arm in ('matched','shuffled'):
        stats[arm]['median_bound_on_mean_pair_logit_gap_gradient_before_weighting']=median(-math.expm1(-2*v['aux']) for v in ss)
res=dict(verified=True,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),updates=len(logs),path_decisions=events,
      controlled_checkpoints=checkpoints,gate=gate,summary=summary,contrasts=C,training_log_audit=stats)
with open('verified_pilot.json','x') as f:json.dump(res,f,indent=2)
print(json.dumps(dict(updates=len(logs),path_decisions=events,gate=gate,training_log_audit=stats),indent=2))
