"""Post-hoc geometry-matched audit of fixed-cutoff corridor decisions."""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
from scipy.optimize import linear_sum_assignment
import numpy as np
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='8f84c80d4fba63e338d13c07ccc475312f41a89cc661551436c1a76fb0353425'
with ZipFile(p) as z:
 assert z.testzip() is None
 d=json.loads(z.read('reta_support_results.json'))
 neg=json.loads(z.read('negative_paths.json'))
 pos=json.loads(z.read('pre_prediction_paths.json'))
thresholds=np.array(d['thresholds'])
stats=[];pairs=[]
for row in d['per_eye']:
 eye=row['eye']
 pos_hit,neg_hit=[np.stack([np.array(a[k])|np.array(b[k]) for a,b in zip(row['native'],row['resized'])]) for k in ('decisions','negative_decisions')]
 def geometry(bank):
  r=[np.array(s) for s in bank]
  return np.array([[np.linalg.norm(a[-1]-a[0]),np.linalg.norm(np.diff(a,axis=0),axis=1).sum()] for a in r])
 p0=np.flatnonzero(~pos_hit[0]);n0=np.flatnonzero(~neg_hit[0])
 pa=geometry(pos[eye])[p0];na=geometry(neg[eye])[n0]
 delta=abs(pa[:,None,:]-na[None,:,:])
 eligible=(delta[:,:,0]<=1)&(delta[:,:,1]<=2)
 cost=np.where(eligible,delta[:,:,0]+delta[:,:,1],1e4)
 i,j=linear_sum_assignment(cost)
 g=eligible[i,j]; ii=p0[i[g]];jj=n0[j[g]]
 ph=pos_hit[:,ii];nh=neg_hit[:,jj]
 # Number of thresholds crossed compares discretized supports; ties retained.
 pr=ph.sum(0);nr=nh.sum(0)
 stats.append(dict(eye=eye,pairs=len(ii),positives_higher=int((pr>nr).sum()),negatives_higher=int((pr<nr).sum()),
                   ties=int((pr==nr).sum()),positive_by_threshold=ph.sum(1).tolist(),negative_by_threshold=nh.sum(1).tolist()))
 pairs.extend(dict(eye=eye,path_positive=int(x),path_negative=int(y),positive_bins=int(a),negative_bins=int(b)) for x,y,a,b in zip(ii,jj,pr,nr))
num=sum(s['pairs'] for s in stats)
con=[s for s in stats if s['pairs']]
result=dict(scope='post-hoc geometry-matched RETA development comparison; not an independent confirmation',
 thresholds=thresholds.tolist(),matched=num,eyes_with_match=len(con),
 positives_higher=sum(s['positives_higher'] for s in stats),negatives_higher=sum(s['negatives_higher'] for s in stats),
 ties=sum(s['ties'] for s in stats),positive_by_threshold=np.sum([s['positive_by_threshold'] for s in stats],axis=0).tolist(),
 negative_by_threshold=np.sum([s['negative_by_threshold'] for s in stats],axis=0).tolist(),per_eye=stats,pairs=pairs)
with open('support_probe/matched_support.json','x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ['pairs','per_eye']},indent=2))
