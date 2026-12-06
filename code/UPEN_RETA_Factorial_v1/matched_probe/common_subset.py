"""Post-hoc paired comparison of view-specific support on the same eligible paths."""
import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
p=Path(sys.argv[1]);a=json.loads(Path('matched_probe/verified_matched.json').read_text())
assert a['sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
with zipfile.ZipFile(p) as z:rows=json.loads(z.read('reta_matched_support.json'))['per_eye']
out=[]
eps=1/4096
for row in rows:
    pairs=[r for r in row['pairs'] if not any(r[k][m][1] for k in ('positive','negative') for m in ('native','resized'))]
    fields={}
    for m in ('native','resized','either'):
        def value(r,k):
            v=r[k]
            return max(v['native'][0],v['resized'][0]) if m=='either' else v[m][0]
        d=np.array([value(r,'positive')-value(r,'negative') for r in pairs])
        fields[m]=dict(net=int(np.sum(d>eps)-np.sum(d< -eps)),win=int(np.sum(d>eps)),loss=int(np.sum(d< -eps)),tie=int(np.sum(abs(d)<=eps)),
                       median=float(np.median(d)),absolute_margin_ge_002=int(np.sum(abs(d)>=.02)),
                       positive_margin_ge_002=int(np.sum(d>=.02)),negative_margin_ge_002=int(np.sum(d<=-.02)))
    out.append(dict(eye=row['eye'],n=len(pairs),**fields))
assert sum(r['n'] for r in out)==342
ix=np.random.default_rng(20261206).integers(0,len(out),size=(30000,len(out)))
summary={}
for m in ('native','resized','either'):
    v=np.array([r[m]['net']/r['n'] for r in out])
    summary[m]={**{k:sum(r[m][k] for r in out) for k in ('win','loss','tie','absolute_margin_ge_002','positive_margin_ge_002','negative_margin_ge_002')},
          'eyes_positive':int((v>0).sum()),'eyes_negative':int((v<0).sum()),
          'equal_eye_net_fraction':float(v.mean()),'descriptive_eye_interval':list(np.quantile(v[ix].mean(1),[.025,.975]))}
audit=dict(scope='same pairs disconnected at .5 in both views; exploratory',count=342,summary=summary,per_eye=out)
with open('matched_probe/common_subset.json','x') as f:json.dump(audit,f,indent=2)
print(json.dumps({k:v for k,v in audit.items() if k!='per_eye'},indent=2))
