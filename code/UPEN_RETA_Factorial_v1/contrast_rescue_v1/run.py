"""Reference-informed contrast intervention, not a deployable preprocessing rule."""
import sys,json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import gaussian_filter
from factorial import load,connected
root=Path.cwd().parent
sys.path[:0]=[str(root/'UPEN_Contrast_Intervention_v1'),str(root/'UPEN_Source_Adapter_Design_v1')]
from intervene import pred
from lw_frozen import initialize
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z: data,_,_=load(z)
banks=json.loads(Path('support_probe/new_equal_geometry_contrast_corridors.json').read_text())['bank']
ref={r['eye']:{p['j']:p for p in r['rows']} for r in json.loads(Path('support_probe/wnet_contrast_matched_results.json').read_text())['per_eye']}
net=initialize();rows=[]
OFFSETS=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]])
for eye,img,f,y,paths in data:
    g=img[:,:,1].astype(np.float32)
    local=gaussian_filter(g*f,4)/np.maximum(1e-8,gaussian_filter(f.astype(np.float32),4))
    contrast=local-g
    pos=img.copy();ctl=img.copy()
    used=np.zeros(f.shape,bool);regions=[]
    for case in banks[eye]:
        j=case['positive_index'];a=ref[eye][j]
        if a['p'][0] or a['n'][0]:continue
        p=np.array(paths[j]);q=np.array(case['negative_corridor'])
        assert np.array_equal(np.diff(p,axis=0),np.diff(q,axis=0))
        shift=q[0]-p[0]
        core=p[max(2,len(p)//5):-max(2,len(p)//5)]
        if len(core)<4:continue
        pp=np.unique((core[:,None,:]+OFFSETS).reshape(-1,2),axis=0);qq=pp+shift
        if min(pp.min(),qq.min())<0 or max(pp.max(),qq.max())>=1024:continue
        ui,uj=pp.T;vi,vj=qq.T
        bounds=[p.min(0)-8,p.max(0)+9,q.min(0)-8,q.max(0)+9]
        s=[np.s_[max(0,c[0]):min(1024,d[0]),max(0,c[1]):min(1024,d[1])] for c,d in zip(bounds[::2],bounds[1::2])]
        if used[s[0]].any() or used[s[1]].any():continue
        # The same integer dose at each corresponding location; only enhance
        # differences already darker than local background in both images.
        darkness=np.minimum(contrast[ui,uj],contrast[vi,vj])
        dose=np.rint(np.clip(.85*darkness,0,20)).astype(np.int16)
        dose=np.minimum(dose,np.minimum(img[ui,uj].min(1),img[vi,vj].min(1)))
        dose=np.where(f[ui,uj]&f[vi,vj],dose,0)
        if int((dose>=2).sum())<6 or dose.sum()<20:continue
        pos[ui,uj]=(img[ui,uj].astype(np.int16)-dose[:,None]).astype(np.uint8)
        ctl[vi,vj]=(img[vi,vj].astype(np.int16)-dose[:,None]).astype(np.uint8)
        for r in s:used[r]=True
        regions.append((j,p,q,int((dose>0).sum()),int(dose.sum())))
        if len(regions)==8:break
    assert regions,eye
    dp=img.astype(np.int16)-pos;dc=img.astype(np.int16)-ctl
    assert dp.min()==dc.min()==0 and np.array_equal(np.bincount(dp.ravel()),np.bincount(dc.ravel()))
    masks={tag:(pred(net,xx,f)>.5)&f for tag,xx in [('clean',img),('on_vessel',pos),('matched_control',ctl)]}
    per=[]
    for j,p,q,n,dose in regions:
        decisions={a:[connected(m,f,p),connected(m,f,q)] for a,m in masks.items()}
        assert decisions['clean']==[False,False], (eye,j)
        per.append(dict(positive_index=j,edit_pixels=n,dose=dose,decisions=decisions))
    rows.append(dict(eye=eye,regions=per))
    print(eye,len(per),{k:[sum(r['decisions'][k][i] for r in per) for i in (0,1)] for k in masks},flush=True)
flat=[q for r in rows for q in r['regions']]
summary={k:dict(positive=sum(r['decisions'][k][0] for r in flat),negative=sum(r['decisions'][k][1] for r in flat)) for k in masks}
result=dict(scope='RETA development frozen Little W-Net; synthetic controlled image intervention. Not U-PEN.',
    eligible=len(flat),test_data=False,training=False,summary=summary,per_eye=rows)
with open('contrast_rescue_v1/cpu_result.json','x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='per_eye'},indent=2))
