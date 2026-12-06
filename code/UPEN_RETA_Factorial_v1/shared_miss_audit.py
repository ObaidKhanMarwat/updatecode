"""Reference-assisted development analysis; not a method or a test."""
import json,hashlib,sys
from pathlib import Path
from zipfile import ZipFile
from scipy.ndimage import distance_transform_edt,gaussian_filter
import numpy as np
from factorial import load
p=Path(sys.argv[1])
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(p)=='d685a51ac4e21617f891eba1c214f80a23c112fc29538e22957b40aa2bb9eb76'
w=Path('../UPEN_RETA_Development_v1/reta_cpu_results.json')
with ZipFile(p) as z:
 assert z.testzip() is None
 data_by={r['eye']:r for r in json.loads(z.read('reta_factorial_results.json'))['per_eye']}
lp={(e['id'],e['path']):e['connected'] for e in json.loads(w.read_text())['events'] if e['mode']=='raw'}
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z: imgs,_,_=load(z)
cases=[]; per=[]
for eye,rgb,fov,truth,routes in imgs:
 a,b=[data_by[eye]['arms'][k]['decisions'] for k in ('native_rgb','resized_rgb')]
 assert len(a)==len(b)==len(routes)
 width=2*distance_transform_edt(truth&fov)
 g=rgb[:,:,1].astype(float)
 bg=gaussian_filter(g*fov,4)/np.maximum(gaussian_filter(fov.astype(float),4),1e-8)
 l=[]
 for j,p in enumerate(routes):
  r,c=np.array(p).T
  contrast=(bg-g)[r,c]
  l.append(dict(j=j,shared_miss=not(a[j] or b[j]),wnet=lp[eye,j],
     width=float(np.median(width[r,c])),contrast=float(np.quantile(contrast,.25))))
 missed=np.array([v['shared_miss'] for v in l]);wid=np.array([v['width'] for v in l]);con=np.array([v['contrast'] for v in l])
 # Overlap-weighted exact-width strata within each eye; do not pool paths as independent.
 pairs=[]
 for x in np.unique(wid):
  i=(wid==x)&missed;j=(wid==x)&~missed
  if i.any() and j.any():pairs.append((min(i.sum(),j.sum()),float(con[i].mean()-con[j].mean())))
 assert pairs
 wd=[np.median(wid[v]) for v in (missed,~missed)]
 row=dict(eye=eye,n=len(l),miss=int(missed.sum()),wnet_rescued=sum(v['shared_miss'] and v['wnet'] for v in l),
   width_miss=float(wd[0]),width_seen=float(wd[1]),width_difference=float(wd[0]-wd[1]),
   matched_weight=int(sum(a for a,b in pairs)),contrast_difference=float(np.average([b for a,b in pairs],weights=[a for a,b in pairs])))
 per.append(row)
 cases.extend(dict(eye=eye,**v) for v in l)
assert len(lp)==len(cases)==857 and sum(r['miss'] for r in per)==398
rng=np.random.default_rng(861206)
boots=rng.integers(0,len(per),size=(30000,len(per)))
def stats(k):
 v=np.array([r[k] for r in per])
 return dict(mean=float(v.mean()),descriptive_ci=list(np.quantile(v[boots].mean(1),[.025,.975])),eyes_negative=int((v<0).sum()))
res=dict(scope='exploratory RETA development, no new inference or fitting, reference-assisted',
         baseline_result_sha256=digest(p) if isinstance(p,Path) else digest(Path(sys.argv[1])),
         wnet_log_sha256=digest(w),paths=857,only_upen_two_views_missed=398,
         wnet_rescued=sum(r['wnet_rescued'] for r in per),eyes_with_wnet_recovery=sum(r['wnet_rescued']>0 for r in per),
         width_diff_px=stats('width_difference'),width_matched_lower_contrast_diff_byte=stats('contrast_difference'),
         per_eye=per,cases=cases)
with open('shared_miss_audit.json','x') as f:json.dump(res,f,indent=2)
print(json.dumps({k:v for k,v in res.items() if k not in ('cases','per_eye')},indent=2))
