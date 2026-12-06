"""Model dependence of train-pair difficulty, frozen Little W-Net only."""
import json,sys
from pathlib import Path
import torch
from hardness_runner import prepare,batch_arrays,report,components,connected,TRAIN,DEV
root=Path.cwd().parents[1]
sys.path.insert(0,str(root/'UPEN_Contrast_Intervention_v1'))
from lw_frozen import initialize
torch.set_num_threads(2);torch.set_num_interop_threads(1)
bank,cat=prepare(root/'UPEN_DRIVE_Pilot_Offline_v1/drive_training_archive.bin',Path.cwd())
assert set(bank)==set(TRAIN) and not set(bank)&set(DEV)
allp=[dict(eye=i,**j) for i,ll in cat.items() for j in ll]
assert len(allp)==251
net=initialize().eval().requires_grad_(False)
rows=[]
with torch.inference_mode():
    for u in range(0,len(allp),4):
        batch=allp[u:u+4]
        x,y,f,c,v=batch_arrays(bank,batch)
        z=net(torch.from_numpy(x).permute(0,3,1,2).float()/255)[:,0]
        assert z.shape==(len(x),192,192) and torch.isfinite(z).all()
        ps=z[torch.arange(len(x))[:,None],c[:,:,0],c[:,:,1]]
        a,b=components(ps[0::2],ps[1::2],torch.from_numpy(v))
        sig=torch.sigmoid((.5-a+b)/.5)
        masks=(z>.0).numpy()&f
        for j,item in enumerate(batch):
            k=2*j
            rows.append(dict(eye=item['eye'],index=item['index'],
               positive_connected=connected(masks[k],f[k],c[k]),
               negative_connected=connected(masks[k+1],f[k+1],c[k+1]),
               positive_support=float(a[j]),negative_support=float(b[j]),
               margin=float(a[j])-float(b[j]),sensitivity_before_weighting=float(sig[j])))
        if len(rows)%64==0 or len(rows)==251:print('AUDITED',len(rows),flush=True)
s=report(rows)
res=dict(scope='fit-only crop mechanics proxy; checkpoint trained by original authors and may have seen these eyes; not validation',
    no_training=True,development_images_opened=0,official_test_images_opened=0,summary=s,rows=rows)
with open('wnet_fit_proxy.json','x') as f:json.dump(res,f,indent=2,allow_nan=False)
print(json.dumps(s,indent=2))
