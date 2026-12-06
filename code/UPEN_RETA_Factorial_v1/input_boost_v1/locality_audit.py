"""Post-hoc causal locality diagnostic for two failures, not part of screening."""
import json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt,label
from factorial import load,connected
from boost import views
root=Path.cwd().parent
sys.path[:0]=[str(root/'UPEN_Contrast_Intervention_v1'),str(root/'UPEN_Source_Adapter_Design_v1')]
from intervene import pred
from lw_frozen import initialize
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
old=json.loads(Path('input_boost_v1/results.json').read_text())
ref=json.loads(Path('support_probe/wnet_contrast_matched_results.json').read_text())
by={r['eye']:{q['j']:q for q in r['rows']} for r in ref['per_eye']}
b=json.loads(Path('support_probe/new_equal_geometry_contrast_corridors.json').read_text())['bank']
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:data,_,_=load(z)
hit=[v for v in old['per_eye'] if v['arms']['persistent_line']['checked_joins']]
assert len(hit)==1 and hit[0]['eye']=='IDRiD_35'
eye,x,f,y,paths=next(v for v in data if v[0]==hit[0]['eye'])
hard=[a for a in b[eye] if not by[eye][a['positive_index']]['p'][0] and not by[eye][a['positive_index']]['n'][0]]
assert len(hard)==len(hit[0]['arms']['persistent_line']['dec'])
neg=[np.array(a['negative_corridor']) for a,d in zip(hard,hit[0]['arms']['persistent_line']['dec']) if d[1]]
assert len(neg)==2 and not any(connected(y,f,p) for p in neg)
out,k=views(x,f);edited=out['persistent_line']
e=(edited!=x).any(axis=2)
dist=[]
for path in neg:
    seeds=np.ones(f.shape,bool);seeds[path[:,0],path[:,1]]=False
    dist.append(distance_transform_edt(seeds))
nearest=np.minimum(*dist)
remove=(nearest<=12)&e
num=int(remove.sum())
assert num>0
far_ix=np.flatnonzero((nearest>=80)&e)
assert len(far_ix)>=num
far=np.zeros_like(e);far.ravel()[np.random.default_rng(20261206).choice(far_ix,num,replace=False)]=True
def revert(mask):
    a=edited.copy();a[mask]=x[mask];return a
local_only=x.copy();local_only[remove]=edited[remove]
net=initialize()
preds={key:(pred(net,im,f)>.5)&f for key,im in [
 ('clean',x),('full_boost',edited),('undo_local',revert(remove)),('undo_equal_remote',revert(far)),('local_only',local_only)]}
checks={key:[connected(m,f,p) for p in neg] for key,m in preds.items()}
assert checks['clean']==[False,False] and checks['full_boost']==[True,True]
assert (revert(remove)!=x).any(2).sum()==(revert(far)!=x).any(2).sum()==k-num
rows=[]
for path,d in zip(neg,dist):
    inside=(d<=3)&f
    rp=preds['full_boost']&inside
    prev=preds['clean']&inside
    new=rp&~prev
    rows.append(dict(edited_pixels_in_corridor=int((e&inside).sum()),new_foreground_in_corridor=int(new.sum()),
                     new_foreground_outside_reference=int((new&~y).sum()),reference_vessel_pixels_in_corridor=int((y&inside).sum())))
d=dict(scope='Post-hoc RETA development failure audit, controlled image undo; proxy Little W-Net, not U-PEN',
   eye=eye,negative_cases=2,edited_pixels=k,undo_pixels_either_arm=num,decisions=checks,local_counts=rows,
   limitations='Controls are reference-negative local corridors, not clinical adjudication; only two cases from one eye.')
with open('input_boost_v1/locality_audit.json','x') as fo:json.dump(d,fo,indent=2)
print(json.dumps(d,indent=2))
