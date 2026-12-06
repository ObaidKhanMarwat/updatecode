import hashlib, json, sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
dev=Path('../UPEN_RETA_Development_v1')
sys.path.insert(0,str(dev))
from rar_members import members
q=json.loads((dev/'locked_subset.json').read_text()); archive=dev/'images.rar'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==q['archive_sha256']
allow=set(q['allowed']); assert all(x.startswith('images/train/') for x in allow)
images={n:b for n,b in members(archive,allow) if b is not None}
assert set(images)==allow
names=['factorial.py','evaluate_gap.py','ridge_core.py','photometry_core.py','photometry_reference.json','source_reference.json','PROTOCOL.md']
path=Path('UPEN_RETA_Development_Factorial.bin')
with ZipFile(path,'x',ZIP_DEFLATED) as out:
    for n in names:out.write(n,n)
    for n in ['locked_subset.json','training_subset_metadata.json','pre_prediction_paths.json','official_README.md']:
        out.write(dev/n,n)
    for n,b in sorted(images.items()):out.writestr(n,b)
with ZipFile(path) as z:
    assert z.testzip() is None
    from factorial import load, masked_metrics, summarize, ARMS
    data,_,_=load(z)
    rows=[]
    for i,x,f,y,routes in data:
        val=masked_metrics((y&f).astype('float32'),y,f,routes)
        assert val['dice']==1 and val['connected']==len(routes)
        rows.append(dict(n=len(routes),arms={a:val for a in ARMS}))
    result,contrasts=summarize(rows)
    assert all(r['connected']==857 for r in result.values())
    assert all(v['mean_pp']==0 for c in contrasts.values() for v in c.values())
d=hashlib.sha256(path.read_bytes()).hexdigest()
Path('BUNDLE_SHA256.txt').write_text(d+'\n')
print('CPU PASS',len(data),len(images),sum(len(r[-1]) for r in data),path.stat().st_size,d)
