"""Read-only/CPU corroboration on the locked RETA development subset."""
import json,sys,hashlib
from pathlib import Path
from zipfile import ZipFile
from statistics import fmean
from factorial import load
from support_runner import threshold_table,THRESHOLDS,synth
root=Path.cwd().parent
sys.path.insert(0,str(root/'UPEN_Source_Adapter_Design_v1'))
sys.path.insert(0,str(root/'UPEN_Contrast_Intervention_v1'))
from intervene import pred
from lw_frozen import initialize
import torch
def main():
    synth()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    zpath=Path('UPEN_RETA_Development_Factorial.bin')
    assert hashlib.sha256(zpath.read_bytes()).hexdigest()=='84fd21cdd0850ab2366621b9cfc0de06b4a7bafdd2f4f0a35311a54a17960ee0'
    with ZipFile(zpath) as z: data,_,_=load(z)
    prior=json.loads((root/'UPEN_RETA_Development_v1/reta_cpu_results.json').read_text())
    prev={(v['id'],v['path']):v['connected'] for v in prior['events'] if v['mode']=='raw'}
    shared={(r['eye'],r['j']):r['shared_miss'] for r in json.loads(Path('shared_miss_audit.json').read_text())['cases']}
    neg=json.loads(Path('fusion_trial/negative_paths.json').read_text())
    model=initialize();rows=[]
    for i,x,f,y,paths in data:
        table=threshold_table(pred(model,x,f),f,y,paths,neg[i])
        assert table[0]['decisions']==[prev[i,j] for j in range(len(paths))]
        eligible=[shared[i,j] and not prev[i,j] for j in range(len(paths))]
        for row in table:
            row['recovered_triple_misses']=sum(a and b for a,b in zip(row['decisions'],eligible))
            row['new_checked_joins']=sum(q and not q0 for q,q0 in zip(row['negative_decisions'],table[0]['negative_decisions']))
        rows.append(dict(eye=i,eligible=sum(eligible),rows=table))
        print(i,'anchor passes',flush=True)
    assert sum(r['eligible'] for r in rows)==343
    summary=[]
    for j,t in enumerate(THRESHOLDS):
        val=[r['rows'][j] for r in rows]
        summary.append(dict(threshold=t,**{k:fmean(v[k] for v in val) for k in ('dice','precision','recall')},
            **{k:sum(v[k] for v in val) for k in ('recovered_triple_misses','new_checked_joins','connected')}))
    result=dict(analysis='Exploratory corroboration; all 12 eyes public training split; thresholds fixed for diagnosis only',
        official_test_images=0,training=False,model='frozen DRIVE Little W-Net',triple_misses_at_050=343,summary=summary,per_eye=rows)
    with open('support_probe/wnet_support_results.json','x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
