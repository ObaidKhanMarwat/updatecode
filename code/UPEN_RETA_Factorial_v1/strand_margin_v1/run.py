import json,sys
from pathlib import Path
from zipfile import ZipFile
from statistics import fmean
from factorial import load,connected,masked_metrics
from margin import test,rank_masks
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
    cand,budget,added=rank_masks(x,p,f)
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
    rows.append(dict(eye=eye,num_eligible=len(rules),fragments=added,budget=budget,arms=vv))
    print(eye,added,{n:(r['repairs'],r['checked_joins']) for n,r in vv.items()},flush=True)
result={}
assert sum(r['num_eligible'] for r in rows)==241
for n in cand:
    result[n]={**{k:fmean(r['arms'][n][k] for r in rows) for k in ('dice','precision')},
        **{k:sum(r['arms'][n][k] for r in rows) for k in ('connected','repairs','checked_joins')}}
a=result['all_soft_centerlines'];q=result['strand_margin']
assert (a['repairs'],a['checked_joins'])==(81,12)
gate=dict(retains_recovery=q['repairs']>=78,reduces_joins=q['checked_joins']<=6,
    beats_or_ties_controls=all(q['repairs']>=c['repairs'] and q['checked_joins']<=c['checked_joins']
        for c in [result['confidence'],result['green_contrast']]),
    precision_loss_le_1pp=result['baseline']['precision']-q['precision']<=.01)
gate['pass']=all(gate.values())
with open('strand_margin_v1/results.json','x') as f:
    json.dump(dict(data='RETA development only',model='frozen Little W-Net CPU proxy, not U-PEN',
        eligible=241,test_opened=False,end_to_end_novel_claim=False,summary=result,gate=gate,per_eye=rows),f,indent=2)
print(json.dumps(dict(summary=result,gate=gate),indent=2))
