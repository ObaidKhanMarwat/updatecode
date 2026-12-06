"""Frozen published Little W-Net CPU proxy. Not U-PEN and not final testing."""
import json,sys
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile
from factorial import load,masked_metrics
from blind_fusion import fuse,synthetic
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'UPEN_Source_Adapter_Design_v1'))
sys.path.insert(0,str(root/'UPEN_Contrast_Intervention_v1'))
from intervene import pred
from lw_frozen import initialize
from photometry_core import controls
import torch
def main():
    synthetic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with ZipFile('UPEN_RETA_Development_Factorial.bin') as arc:
        data,refs,_=load(arc)
    anchor=json.loads((root/'UPEN_RETA_Development_v1/reta_cpu_results.json').read_text())
    anchors={r['id']:r for r in anchor['records']}
    net=initialize()
    records=[]
    for i,x,f,y,paths in data:
        norm=controls(x,f,refs['rgb_reference'],refs['source_median'])['affine_rgb']
        a,b=pred(net,x,f),pred(net,norm,f)
        out={}
        for label,m in fuse(x,f,a,b).items():
            v=masked_metrics(m.astype('float32'),y,f,paths)
            if label in ('primary','donor'):
                old=anchors[i]['modes']['raw' if label=='primary' else 'rgb_adjustment']
                assert v['connected']==old['connections'] and abs(v['dice']-old['dice'])<1e-10
            out[label]=v
        records.append(dict(eye=i,arms=out,n=len(paths)))
        print(i,{k:v['connected'] for k,v in out.items()},flush=True)
    summary={k:{**{m:fmean(r['arms'][k][m] for r in records) for m in ('dice','precision','recall')},
          'connected':sum(r['arms'][k]['connected'] for r in records),
          'false_positive_pixels':sum(r['arms'][k]['fp'] for r in records)} for k in out}
    with open('fusion_cpu_proxy_results.json','x') as f:
        json.dump(dict(stage='RETA development frozen W-Net CPU proxy',training=False,test_images=0,summary=summary,records=records),f,indent=2,allow_nan=False)
    print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
