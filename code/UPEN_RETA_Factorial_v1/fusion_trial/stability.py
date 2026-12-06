import hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='ac55ea489ff558558e60f63e089db4bef6c1f0b5c3684bedc8139f126cb647af'
with zipfile.ZipFile(p) as z:r=json.loads(z.read('reta_fusion_results.json'))['per_eye']
assert len(r)==12
idx=np.random.default_rng(721206).integers(0,12,size=(30000,12))
def calc(a,b):
   delta=np.array([eye['arms'][a]['connected']-eye['arms'][b]['connected'] for eye in r])
   path=100*delta/np.array([eye['n'] for eye in r])
   def pp(k):return np.array([100*(x['arms'][a][k]-x['arms'][b][k]) for x in r])
   def effects(v):return {'mean':float(v.mean()),'descriptive_bootstrap':list(np.quantile(v[idx].mean(1),[.025,.975]))}
   return dict(eyes_win=int(sum(delta>0)),eyes_tie=int(sum(delta==0)),eyes_loss=int(sum(delta<0)),count_delta=int(delta.sum()),
      leave_one_out_range=[int((delta.sum()-delta).min()),int((delta.sum()-delta).max())],path_pp=effects(path),
      dice_pp=effects(pp('dice')),precision_pp=effects(pp('precision')),by_eye=delta.tolist())
result={str(q):calc(f'contrast{q}',f'confidence{q}') for q in (25,50,75)}
result['contrast75_vs_centerline_all']=calc('contrast75','centerline_all')
result['contrast75_vs_primary']=calc('contrast75','primary')
with open('fusion_trial/verified_stability.json','x') as f:json.dump(result,f,indent=2,allow_nan=False)
print(json.dumps(result,indent=2))
