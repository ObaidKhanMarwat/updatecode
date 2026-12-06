import base64,zlib,hashlib,json
from pathlib import Path
dst=Path('support_probe')
s=Path('factorial.py').read_text()
s=s.replace("ARMS=('native_raw','native_rgb','resized_raw','resized_rgb')","THRESHOLDS=(.50,.45,.40,.30,.20,.10)")
a=s.index('def summarize(');b=s.index('def execute(',a)
s=s[:a]+'''def threshold_table(p,f,y,routes,negative):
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

'''+s[b:]
s=s.replace('def execute(args,data,photo,source):','''def execute(args,data,photo,source):
    synth()
    here=Path(__file__).parent
    negatives=json.loads((here/'negative_paths.json').read_text())
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(negatives)==12 and sum(map(len,negatives.values()))==288''')
a=s.index('            arms={}');b=s.index("\n    with (args.out/'reta_factorial_results.json')",a)
s=s[:a]+'''            bad=negatives[eye]
            assert not any(connected(y,f,q) for q in bad)
            n,_=inference(adj,1.)
            b,_=inference(adj,scale)
            table_n=threshold_table(n,f,y,paths,bad)
            table_b=threshold_table(b,f,y,paths,bad)
            assert table_n[0]['decisions']==anchors[eye]['native_rgb'], f'Anchor changed on {eye} native'
            assert table_b[0]['decisions']==anchors[eye]['resized_rgb'], f'Anchor changed on {eye} resized'
            row=dict(eye=eye,n=len(paths),native=table_n,resized=table_b,seconds=time.monotonic()-start)
            rows.append(row)
            log.write(json.dumps(row)+'\\n');log.flush()
            print(eye,'anchors match',flush=True)
    assert sum(not(x or y) for r in rows for x,y in zip(r['native'][0]['decisions'],r['resized'][0]['decisions']))==398
    results=summary(rows)
    payload=dict(scope='RETA development threshold probe, not a tuned method',training=False,official_test_images=0,
        checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,gpu=torch.cuda.get_device_name(0),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,path_count=857,negative_count=288,shared_misses=398,
        thresholds=list(THRESHOLDS),summary=results,per_eye=rows)
'''+s[b:]
s=s.replace('reta_factorial_results.json','reta_support_results.json')
compile(s,'support_runner.py','exec')
ns={'__name__':'_test'};exec(s,ns);ns['synth']()
# Exercise the summary and JSON serialization, not just module compilation.
import numpy as np
f=np.ones((32,32),bool);y=np.zeros_like(f); y[16,3:27]=True
path=[[[16,x] for x in range(3,27)]]
p=y.astype(np.float32)*.35
tab=ns['threshold_table'](p,f,y,path,[])
out=ns['summary']([dict(native=tab,resized=tab)])
assert out[2]['recovered_of_398_in_either']==0 and out[3]['recovered_of_398_in_either']==1
json.dumps(out,allow_nan=False)
(dst/'support_runner.py').write_text(s)
(dst/'SUPPORT_PROTOCOL.md').write_text('''RETA development only. Epoch-19 U-PEN, same 12 images, FOV, fixed DRIVE RGB mapping, and native/resize policies. Exact prior threshold-0.50 positive decisions must match. At strict greater-than thresholds 0.50, 0.45, 0.40, 0.30, 0.20, 0.10, record paths connected in either individual view (not a fused mask) among the 398 misses at 0.50. Record new joins among 288 fixed reference-negative corridors and paired per-eye Dice/precision/recall for each view. Threshold support is a reference-assisted diagnostic, not a threshold recommendation or a new method. No fitting or independent tests.
''')
files={'support_runner.py':dst/'support_runner.py','SUPPORT_PROTOCOL.md':dst/'SUPPORT_PROTOCOL.md',
       **{n:Path('fusion_trial',n) for n in ('negative_paths.json','anchor_paths.json')}}
c=Path('UPEN_RETA_Kaggle_Cell.txt').read_text()
c=c.replace('upen_reta_factorial_','upen_reta_support_')
c=c.replace("restore = run/'isolated_wheels'",'PAYLOADS = '+repr({n:(base64.b64encode(zlib.compress(f.read_bytes(),9)).decode(),hashlib.sha256(f.read_bytes()).hexdigest()) for n,f in files.items()})+'''
import base64,zlib
for name,(blob,digest) in PAYLOADS.items():
    data=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(data).hexdigest()==digest
    with (run/name).open('xb') as f:
        f.write(data)
restore = run/'isolated_wheels'
''')
c=c.replace("str(run/'factorial.py')","str(run/'support_runner.py')").replace('UPEN_RETA_Factorial_Results.zip','UPEN_RETA_Support_Results.zip').replace("'per_eye.jsonl','reta_factorial_results.json'","*PAYLOADS,'per_eye.jsonl','reta_support_results.json'")
compile(c,'Kaggle cell','exec')
(dst/'UPEN_RETA_Support_Kaggle_Cell.txt').write_text(c)
print('CPU PASS | monotone threshold decisions, .50 anchor logic, summary, JSON and cell compilation')
