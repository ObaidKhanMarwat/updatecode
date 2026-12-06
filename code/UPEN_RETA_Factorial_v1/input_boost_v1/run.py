import json,sys
from pathlib import Path
from zipfile import ZipFile
from statistics import fmean
from factorial import load,connected,masked_metrics
from boost import test,views
root=Path.cwd().parent
sys.path[:0]=[str(root/'UPEN_Contrast_Intervention_v1'),str(root/'UPEN_Source_Adapter_Design_v1')]
from intervene import pred
from lw_frozen import initialize
import torch
test()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:data,_,_=load(z)
bank=json.loads(Path('support_probe/new_equal_geometry_contrast_corridors.json').read_text())['bank']
proxy=json.loads(Path('support_probe/wnet_contrast_matched_results.json').read_text())['per_eye']
old={r['eye']:{v['j']:v for v in r['rows']} for r in proxy}
model=initialize();rows=[]
for eye,x,f,y,paths in data:
    p=pred(model,x,f)
    transformed,k=views(x,f)
    cand={name:((p if name=='baseline' else pred(model,img,f))>.5)&f for name,img in transformed.items()}
    clean=old[eye]
    rules=[]
    for r in bank[eye]:
        j=r['positive_index']
        if clean[j]['p'][0] or clean[j]['n'][0]:
            continue
        rules.append((j,r['negative_corridor']))
    vv={}
    for name,m in cand.items():
        dec=[]
        for j,q in rules:
            a,b=connected(m,f,paths[j]),connected(m,f,q)
            if name=='baseline':
                t=0
                assert a==clean[j]['p'][t] and b==clean[j]['n'][t]
            dec.append([a,b])
        pix=masked_metrics(m.astype('float32'),y,f,paths)
        vv[name]=dict(dice=pix['dice'],precision=pix['precision'],connected=pix['connected'],
                      repairs=sum(a for a,b in dec),checked_joins=sum(b for a,b in dec),dec=dec)
    rows.append(dict(eye=eye,num_eligible=len(rules),edit_pixels_each=k,arms=vv))
    print(eye,k,{n:(r['repairs'],r['checked_joins']) for n,r in vv.items()},flush=True)
result={}
assert sum(r['num_eligible'] for r in rows)==241
for n in cand:
    result[n]={**{k:fmean(r['arms'][n][k] for r in rows) for k in ('dice','precision')},
        **{k:sum(r['arms'][n][k] for r in rows) for k in ('connected','repairs','checked_joins')}}
v=result['persistent_line']; competing=[result['green_only'],result['ridge_only']]
gate=dict(improvement=all(v['repairs']>=other['repairs']+4 for other in competing),
          joins=all(v['checked_joins']<=other['checked_joins'] for other in competing),
          precision_loss_le_1pp=result['baseline']['precision']-v['precision']<=.01)
gate['pass']=all(gate.values())
with open('input_boost_v1/results.json','x') as f:
    json.dump(dict(data='RETA development only',model='frozen Little W-Net CPU proxy, not U-PEN',
        eligible=241,test_opened=False,end_to_end_novel_claim=False,summary=result,gate=gate,per_eye=rows),f,indent=2)
print(json.dumps(dict(summary=result,gate=gate),indent=2))
