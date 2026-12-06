"""Audit a completed threshold-support result archive, without rerunning inference."""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
from statistics import fmean
root=Path(__file__).resolve().parent
archive=Path(sys.argv[1])
with ZipFile(archive) as z:
    assert z.testzip() is None
    for n in ('support_runner.py','SUPPORT_PROTOCOL.md'):
        assert z.read(n)==(root/n).read_bytes()
    for n in ('negative_paths.json','anchor_paths.json'):
        assert z.read(n)==(root.parent/'fusion_trial'/n).read_bytes()
    d=json.loads(z.read('reta_support_results.json'));rows=d['per_eye']
    anchors=json.loads(z.read('anchor_paths.json'))
    assert rows==[json.loads(s) for s in z.read('per_eye.jsonl').splitlines()]
assert d['epoch']==19 and d['official_test_images']==0 and d['training'] is False
assert d['checkpoint_sha256']=='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
assert d['protocol_fingerprint']=='91403937248807430e2b57cdeba17cd5e6736d3cf1693ec0875ff08e82dcad80'
assert [r['eye'] for r in rows]==list(anchors) and len(rows)==12
assert sum(r['n'] for r in rows)==857 and d['negative_count']==288
assert d['thresholds']==[.50,.45,.40,.30,.20,.10] and d['shared_misses']==398
keys=('decisions','negative_decisions')
for row in rows:
    for arm,anchor in [('native','native_rgb'),('resized','resized_rgb')]:
        table=row[arm]
        assert len(table)==6 and table[0]['decisions']==anchors[row['eye']][anchor]
        for k,n in zip(keys,[row['n'],24]):
            for v in table:
                assert len(v[k])==n and all(type(q) is bool for q in v[k])
            assert all(not x or y for a,b in zip(table,table[1:]) for x,y in zip(a[k],b[k]))
        for m in table:
            a,b,c=(m[k] for k in ('tp','fp','fn'))
            assert m['connected']==sum(m['decisions'])
            assert m['dice']==2*a/(2*a+b+c) and m['precision']==a/max(1,a+b) and m['recall']==a/(a+c)
summary=[]
for j,t in enumerate(d['thresholds']):
    res={'threshold':t}
    for k,out_key in zip(keys,('recovered_of_398_in_either','new_checked_joins_in_either')):
        res[out_key]=sum(sum((a or b) and not (c or e) for a,b,c,e in zip(row['native'][j][k],row['resized'][j][k],
            row['native'][0][k],row['resized'][0][k])) for row in rows)
    for arm in ('native','resized'):
        vals=[row[arm][j] for row in rows]
        res[arm]={k:fmean(v[k] for v in vals) for k in ('dice','precision','recall')}
        res[arm]['connected']=sum(v['connected'] for v in vals)
        res[arm]['new_checked_joins']=sum(sum(a and not b for a,b in zip(row[arm][j]['negative_decisions'],row[arm][0]['negative_decisions'])) for row in rows)
    summary.append(res)
assert summary==d['summary']
report=dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),decisions=2*6*(857+288),
            verified=True,classification='development-only; no threshold recommendation',summary=summary)
with (root/'verified_support.json').open('x') as f:
    json.dump(report,f,indent=2,allow_nan=False)
print(json.dumps(report,indent=2))
