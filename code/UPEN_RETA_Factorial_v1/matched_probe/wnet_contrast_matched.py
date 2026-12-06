"""CPU proxy experiment: shape-matched negatives, never user test images."""
import json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from factorial import load,connected
from support_runner import THRESHOLDS
root=Path.cwd().parent
sys.path[:0]=[str(root/'UPEN_Contrast_Intervention_v1'),str(root/'UPEN_Source_Adapter_Design_v1')]
from intervene import pred
from lw_frozen import initialize
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
posdata=json.loads(Path('support_probe/wnet_support_results.json').read_text())
prior={r['eye']:r['rows'] for r in posdata['per_eye']}
bank=json.loads(Path('support_probe/new_equal_geometry_contrast_corridors.json').read_text())['bank']
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:data,_,_=load(z)
model=initialize();res=[]
for eye,x,f,y,routes in data:
 p=pred(model,x,f)
 masks=[(p>t)&f for t in THRESHOLDS]
 rows=[]
 for v in bank[eye]:
  j=v['positive_index'];q=v['negative_corridor']
  ph=[connected(m,f,routes[j]) for m in masks]
  assert ph==[r['decisions'][j] for r in prior[eye]]
  nh=[connected(m,f,q) for m in masks]
  rows.append(dict(j=j,p=ph,n=nh))
 res.append(dict(eye=eye,rows=rows))
 print(eye,len(rows),flush=True)
all_rows=[r for eye in res for r in eye['rows']]
paired=[r for r in all_rows if not r['p'][0] and not r['n'][0]]
summary=dict(total=len(all_rows),both_disconnected_at_050=len(paired),pos_support_higher=sum(sum(r['p'])>sum(r['n']) for r in paired),
 neg_support_higher=sum(sum(r['p'])<sum(r['n']) for r in paired),
 ties=sum(sum(r['p'])==sum(r['n']) for r in paired),thresholds=list(THRESHOLDS),
 positive_counts=[sum(r['p'][j] for r in paired) for j in range(len(THRESHOLDS))],
 negative_counts=[sum(r['n'][j] for r in paired) for j in range(len(THRESHOLDS))])
with open('support_probe/wnet_contrast_matched_results.json','x') as f:
 json.dump(dict(scope='exploratory CPU proxy; frozen W-Net not U-PEN; shape and contrast matched reference controls; no independent test',summary=summary,per_eye=res),f,indent=2)
print(json.dumps(summary,indent=2))
