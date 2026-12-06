"""Independently audit U-PEN matched corridor results and reaggregate."""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
from statistics import median
here=Path(__file__).resolve().parent
p=Path(sys.argv[1])
with ZipFile(p) as z:
    assert z.testzip() is None
    for n in ('matched_runner.py','PROBE_PROTOCOL.md'):assert z.read(n)==(here/n).read_bytes()
    assert z.read('new_equal_geometry_corridors.json')==(here.parent/'support_probe/new_equal_geometry_corridors.json').read_bytes()
    assert z.read('anchor_paths.json')==(here.parent/'fusion_trial/anchor_paths.json').read_bytes()
    d=json.loads(z.read('reta_matched_support.json'))
    bank=json.loads(z.read('new_equal_geometry_corridors.json'))['bank']
    assert d['per_eye']==[json.loads(s) for s in z.read('per_eye.jsonl').splitlines()]
assert d['checkpoint_sha256']=='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
assert d['protocol_fingerprint']=='91403937248807430e2b57cdeba17cd5e6736d3cf1693ec0875ff08e82dcad80'
assert d['epoch']==19 and not d['training'] and d['official_test_images']==0
assert d['thresholds']==[.5,.45,.4,.3,.2,.1]
eyes=d['per_eye'];rr=[p for v in eyes for p in v['pairs']]
assert [r['eye'] for r in eyes]==list(bank) and len(eyes)==12 and len(rr)==398
for e in eyes:
    assert [r['positive_index'] for r in e['pairs']]==[r['positive_index'] for r in bank[e['eye']]]
for r in rr:
    for k in ('positive','negative'):
        for a,(s,b,h) in r[k].items():
            assert 0<=s<=1 and type(b) is bool and len(h)==6
            assert h[0]==b and all(type(x) is bool for x in h)
            assert all(not x or y for x,y in zip(h,h[1:]))
            if k=='positive':assert not b
            for t,v in zip(d['thresholds'],h):
                if v:assert s+1/4096>=t
                else:assert s<=t
summary={}
for a in ('native','resized','either'):
    def state(r,k):
        x,y=[r[k][q] for q in ('native','resized')]
        if a!='either':return r[k][a]
        return max(x[0],y[0]),x[1] or y[1],[j or k for j,k in zip(x[2],y[2])]
    negative_live=0;N=0;diff=[];positives=[0]*6;negatives=[0]*6
    for r in rr:
        x,y=state(r,'positive'),state(r,'negative')
        negative_live+=int(y[1])
        if x[1] or y[1]:continue
        N+=1;diff.append(x[0]-y[0])
        positives=[i+int(j) for i,j in zip(positives,x[2])]
        negatives=[i+int(j) for i,j in zip(negatives,y[2])]
    e=1/4096
    summary[a]=dict(pairs=len(rr),negative_already_at_050=negative_live,both_disconnected_at_050=N,
       positive_higher=sum(v>e for v in diff),negative_higher=sum(v< -e for v in diff),tied=sum(abs(v)<=e for v in diff),
       median_support_margin=median(diff) if diff else None,table=[dict(threshold=t,positive_connected=m,negative_connected=n)
                              for t,m,n in zip(d['thresholds'],positives,negatives)])
assert summary==d['summary']
out=dict(verified=True,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),summary=summary,
         scope='reference-assisted development analysis, no independent test or novel method')
with (here/'verified_matched.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
print(json.dumps(out,indent=2))
