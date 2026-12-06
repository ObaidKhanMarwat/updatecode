import base64,hashlib,json,zlib,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path.cwd()))
from blind_fusion import thin,synthetic
from factorial import load,connected
P=Path('fusion_trial')
synthetic()
# Freeze reference-only negative corridors before any fusion predictions are available.
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:
 data,_,_=load(z)
neg={}
for eye,x,f,y,pos in data:
    sk=np.argwhere(thin(y&f))
    sta=np.random.default_rng(1206).permutation(len(sk))
    tree=cKDTree(sk)
    mids=[];routes=[]
    for j in sta:
        a=sk[j]
        if min(a.min(),1023-a.max())<25 or not f[a[0]-20:a[0]+21,a[1]-20:a[1]+21].all():continue
        nn=sorted(tree.query_ball_point(a,14))
        for k in nn:
            b=sk[k];d=np.linalg.norm(b-a)
            if not 9<=d<=14:continue
            mid=(a+b)/2
            if any(np.linalg.norm(mid-c)<25 for c in mids):continue
            if y[tuple(np.rint(mid).astype(int))]:continue
            line=np.rint(np.linspace(a,b,1+int(np.max(abs(b-a))))).astype(int)
            if connected(y,f,line):continue
            routes.append(line.tolist());mids.append(mid)
            break
        if len(routes)==24:break
    assert len(routes)==24,(eye,len(routes))
    neg[eye]=routes
print('NEGATIVE BANK PASS',sum(map(len,neg.values())))
(P/'negative_paths.json').write_text(json.dumps(neg,separators=(',',':')))
from zipfile import ZipFile
ref=list(Path('..').glob('library-read-*/UPEN_RETA_Factorial_Results.zip'))
ref=[p for p in ref if hashlib.sha256(p.read_bytes()).hexdigest()=='d685a51ac4e21617f891eba1c214f80a23c112fc29538e22957b40aa2bb9eb76']
assert len(ref)==1
with ZipFile(ref[0]) as z:
 d=json.loads(z.read('reta_factorial_results.json'))
anchors={r['eye']:{k:r['arms'][k]['decisions'] for k in ('native_rgb','resized_rgb')} for r in d['per_eye']}
(P/'anchor_paths.json').write_text(json.dumps(anchors,separators=(',',':')))
s=Path('factorial.py').read_text()
s=s.replace('def execute(args,data,photo,source):','''def execute(args,data,photo,source):
    from blind_fusion import fuse, synthetic
    synthetic()
    base=Path(__file__).parent
    negatives=json.loads((base/'negative_paths.json').read_text())
    anchors=json.loads((base/'anchor_paths.json').read_text())
    assert len(negatives)==12 and sum(map(len,negatives.values()))==288''')
start=s.index('            arms={}\n')
end=s.index('            row=dict',start)
s=s[:start]+'''            n,_=inference(adj,1.)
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
'''+s[end:]
start=s.index('    payload=dict(')
end=s.index('    with (args.out',start)
s=s[:start]+'''    summary={}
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
'''+s[end:]
s=s.replace('reta_factorial_results.json','reta_fusion_results.json')
s=s.replace("print('COMPLETE',json.dumps(payload['summary'],indent=2),flush=True)","print('COMPLETE',json.dumps(dict(summary=summary,gate=gate),indent=2),flush=True)")
compile(s,'fusion_runner.py','exec')
(P/'fusion_runner.py').write_text(s)
protocol='''RETA development follow-up; no training or independent tests.
Candidate = budgeted thin donor mask ranked by raw green local contrast using a fixed Gaussian-4 background estimate.
Fixed controls: native+RGB; resized+RGB; mask union; all donor centerline; matching donor-confidence ranks.
Primary budget 75% of donor-only centerline pixels per image, fixed after CPU proxy and before U-PEN fusion; other budgets descriptive sensitivity.
Exact source anchors checked in each eye. Positive bank 857 frozen paths; 288 precomputed reference-negative local corridors, not a whole-image false-join rate.
Preliminary pass: at least 4 added positive paths over both native and confidence at 75%, wins over confidence on >=3 eyes, <=1 pp precision loss and <=0.5 pp Dice loss against native, no more new checked joins than either confidence or all-centerline, and at least as many positive connections as all-centerline.
Pass only merits further development; it does not establish novelty or independence. No threshold tuning.
'''
(P/'FUSION_PROTOCOL.md').write_text(protocol)
names={'fusion_runner.py':P/'fusion_runner.py','blind_fusion.py':Path('blind_fusion.py'),
       **{n:P/n for n in ('negative_paths.json','anchor_paths.json','FUSION_PROTOCOL.md')}}
cell=Path('UPEN_RETA_Kaggle_Cell.txt').read_text().replace('upen_reta_factorial_','upen_reta_fusion_')
cell=cell.replace("restore = run/'isolated_wheels'",'PAYLOADS = '+repr({n:(base64.b64encode(zlib.compress(f.read_bytes(),9)).decode(),hashlib.sha256(f.read_bytes()).hexdigest()) for n,f in names.items()})+'''
import base64,zlib
for name,(blob,digest) in PAYLOADS.items():
    data=zlib.decompress(base64.b64decode(blob))
    assert hashlib.sha256(data).hexdigest()==digest
    with (run/name).open('xb') as f:
        f.write(data)
restore = run/'isolated_wheels' ''')
cell=cell.replace("str(run/'factorial.py')","str(run/'fusion_runner.py')").replace('UPEN_RETA_Factorial_Results.zip','UPEN_RETA_Fusion_Results.zip').replace("'per_eye.jsonl','reta_factorial_results.json'","*PAYLOADS,'per_eye.jsonl','reta_fusion_results.json'")
compile(cell,'kaggle_cell','exec')
(P/'UPEN_RETA_Fusion_Kaggle_Cell.txt').write_text(cell)
print('PASS | compiled checked cell | all five payloads pinned')
