import sys,io,json,hashlib
from pathlib import Path
from statistics import fmean
import numpy as np
from PIL import Image
import torch
HERE=Path(__file__).resolve().parent;R=HERE.parent
from rar_members import members
sys.path.insert(0,str(R/'UPEN_Local_Robustness_v1'))
from freeze_gap_paths import candidates
from evaluate_gap import connected
from local_edit import choose,metric
sys.path.insert(0,str(R/'UPEN_Contrast_Intervention_v1'))
from intervene import pred
from lw_frozen import initialize
sys.path.insert(0,str(R/'UPEN_Cross_Backbone_Diagnostic_v1'))
from photometry_core import controls
def main():
    q=json.loads((HERE/'locked_subset.json').read_text())
    m=json.loads((HERE/'training_subset_metadata.json').read_text())
    p=HERE/'images.rar';assert hashlib.sha256(p.read_bytes()).hexdigest()==q['archive_sha256']
    allow=set(q['allowed']);assert len(allow)==36 and all(n.startswith('images/train/') for n in allow)
    raw={n:b for n,b in members(p,allow) if b is not None}
    assert set(raw)==allow and all(hashlib.sha256(b).hexdigest()==m[n]['sha256'] for n,b in raw.items())
    ref=json.loads((R/'UPEN_Cross_Backbone_Diagnostic_v1/photometry_reference.json').read_text())
    def get(n,rgb):
        with Image.open(io.BytesIO(raw[n])) as im:
            return np.array(im.convert('RGB' if rgb else 'L'))
    inputs={}; frozen={}
    for i in q['selected_ids']:
        g=get(f'images/train/img/{i}.jpg',True)
        f=get(f'images/train/mask/{i}_mask.png',False)>127
        y=get(f'images/train/vessel/{i}_vessel.png',False)>127
        assert g.shape[:2]==f.shape==y.shape and f.any() and (y&f).any()
        routes=candidates(y&f,f)
        frozen[i]=[z['path_yx'] for z in routes]
        inputs[i]=g,y,f,routes
    with open('pre_prediction_paths.json','x') as f:json.dump(frozen,f)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model=initialize();records=[];events=[]
    for i,(g,y,f,routes) in inputs.items():
        norm=controls(g,f,ref['rgb_reference'],ref['source_median'])['affine_rgb']
        masks={k:(pred(model,z,f)>.5)&f for k,z in {'raw':g,'rgb_adjustment':norm}.items()}
        rec=dict(id=i,reference_area=int((y&f).sum()),routes=len(routes),modes={})
        for k,v in masks.items():
            a=[bool(connected(v,f,t['path_yx'])) for t in routes]
            rec['modes'][k]=dict(**metric(v,y&f,f),connections=sum(a))
            events.extend(dict(id=i,mode=k,path=j,connected=b) for j,b in enumerate(a))
        try:
            sel,edits=choose(g,y,f,routes,(.70,))
        except AssertionError as e:
            # The function asserts both eligibility and balanced perturbations:
            # distinguish the eligibility assertion from any other failure.
            import traceback
            assert 'assert len(sel)>=4' in traceback.format_exc(),str(e)
            rec['intervention']=None
        else:
            base=masks['raw']
            all_masks={'clean':base,**{a:(pred(model,z,f)>.5)&f for a,z in edits.items()}}
            dec={a:[bool(connected(v,f,routes[j]['path_yx'])) for j in sel] for a,v in all_masks.items()}
            rec['intervention']=dict(ids=sel,decisions=dec,pixel_changes={a:int((z!=g).any(axis=2).sum()) for a,z in edits.items()})
        records.append(rec)
        print(i,len(routes),[(k,v['connections'],round(v['dice'],3)) for k,v in rec['modes'].items()],
              None if rec['intervention'] is None else [sum(z) for z in rec['intervention']['decisions'].values()],flush=True)
    summary={k:{**{n:fmean(r['modes'][k][n] for r in records) for n in ('dice','precision','recall')},
                'connections':sum(r['modes'][k]['connections'] for r in records)} for k in ('raw','rgb_adjustment')}
    use=[x for x in records if x['intervention'] is not None]
    eff={x['id']:sum(x['intervention']['decisions']['placebo0.70'])-sum(x['intervention']['decisions']['target0.70']) for x in use}
    s=dict(scope='fresh RETA development; public train members only; no fitting or final test',fitted=False,test_members_decoded=0,
       image_count=len(records),positive_checks=sum(x['routes'] for x in records),summary=summary,intervention_effect=eff,
       intervention_checks=sum(len(x['intervention']['ids']) for x in use),records=records,events=events)
    with open('reta_cpu_results.json','x') as f:json.dump(s,f,indent=2)
    print('COMPLETE',json.dumps({k:v for k,v in s.items() if k not in ('records','events')}),flush=True)
if __name__=='__main__':main()
