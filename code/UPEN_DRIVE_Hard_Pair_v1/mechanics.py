"""Executed CPU gradient and data-layout check; zero weight updates."""
import json,hashlib,sys,io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from scipy.ndimage import distance_transform_edt
from pair_loss import hard_pair
from torch.nn import functional as F
R=Path.cwd().parent
W=R/'UPEN_Contrast_Intervention_v1'
sys.path.insert(0,str(W));from lw_frozen import initialize
torch.set_num_threads(2);torch.set_num_interop_threads(1)
J=Path('fit_bank.json')
assert hashlib.sha256(J.read_bytes()).hexdigest()=='657e9bae26995b7c1c36238a061f36771338ec363f7a49bf314277280fa78328'
bk=json.loads(J.read_text())
def synth():
    p=torch.zeros((3,20),requires_grad=True)
    n=torch.linspace(-.6,1.,60).reshape(3,20).requires_grad_()
    m=torch.ones_like(p,dtype=torch.bool);m[:,:5]=False;m[:,-5:]=False
    L=hard_pair(p,n,m,'paired');gp,gn=torch.autograd.grad(L,(p,n))
    assert (gp[m]<0).all() and (gn[m]>0).all() and (gp[~m]==0).all() and (gn[~m]==0).all()
    alt=torch.cat([n[:1]+2,n[1:]],dim=0)
    shifted=torch.autograd.grad(hard_pair(p,alt,m,'paired'),p)[0]
    expected=torch.autograd.grad(hard_pair(p,alt,m,'independent'),p)[0]
    plain=torch.autograd.grad(hard_pair(p,n,m,'independent'),p)[0]
    assert shifted[0].norm()>gp[0].norm() and torch.equal(plain,expected)
    return float(L)
loss=synth(); print('SYNTHETIC PASS | both logit signs | protected samples zero | opponent dependence',flush=True)
archive=R/'UPEN_DRIVE_Pilot_Offline_v1/drive_training_archive.bin'
with archive.open('rb') as z:assert hashlib.file_digest(z,'sha256').hexdigest()==bk['archive_sha256']
fit={};prep={}
with ZipFile(archive) as z:
    for eye in bk['fit']:
        def op(path,mode):
            with Image.open(io.BytesIO(z.read(path))) as a:return np.array(a.convert(mode))
        y=op(f'training/1st_manual/{eye}_manual1.gif','L')>127
        f=op(f'training/mask/{eye}_training_mask.gif','L')>127
        back=distance_transform_edt(~y)
        count=0
        for row in bk['per_eye'][str(eye)]['pairs']:
            pr=np.asarray(row['pos']);nr=np.asarray(row['neg']);ri,rj=nr.T
            mask=(back[ri,rj]>=1.5)&f[ri,rj]
            assert (y[tuple(pr.T)]&f[tuple(pr.T)]).all()
            if mask.sum()<4:continue
            assert (~y[ri[mask],rj[mask]]).all()
            count+=1
            if eye in (22,26,34,39) and eye not in prep:
                x=op(f'training/images/{eye}_training.tif','RGB')
                def crop(q):
                    h,w=y.shape
                    top,left=np.clip(q[10]-96,0,np.array([h-192,w-192]))
                    loc=q-np.array([top,left])
                    assert 0<=loc.min()<=loc.max()<192
                    return x[top:top+192,left:left+192],loc
                prep[eye]=(crop(pr),crop(nr),mask)
        fit[str(eye)]=count
assert sum(fit.values())>=160 and sum(q>=10 for q in fit.values())>=12
net=initialize()
names=[n for n,p in net.named_parameters() if p.requires_grad]
def modelhash():
    h=hashlib.sha256()
    for n,p in net.state_dict().items():
        h.update(n.encode());h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()
before=modelhash()
x=[];pts=[];masks=[]
for (im,p),(jn,q),m in prep.values():
    x.extend((im,jn));pts.extend((p,q));masks.append(m)
x=torch.from_numpy(np.stack(x)).permute(0,3,1,2).float()/255
z=net(x)
assert z.shape==(8,1,192,192),z.shape
v=torch.stack([z[j,0,r[:,0],r[:,1]] for j,r in enumerate(pts)])
p,n=v[0::2],v[1::2]; m=torch.from_numpy(np.asarray(masks))
a=hard_pair(p,n,m,'paired');b=hard_pair(p,n,m,'independent')
gp,gn=torch.autograd.grad(a,(p,n),retain_graph=True)
assert (gp[m]<0).all() and (gn[m]>0).all() and (gp[~m]==0).all() and (gn[~m]==0).all()
vars=[q for q in net.parameters() if q.requires_grad]
ga=torch.autograd.grad(a,vars,retain_graph=True,allow_unused=True)
gb=torch.autograd.grad(b,vars,allow_unused=True)
ga,gb=[torch.cat([z.reshape(-1) for z in s if z is not None]) for s in (ga,gb)]
assert ga.shape==gb.shape and torch.isfinite(ga).all() and torch.isfinite(gb).all()
cos=float(F.cosine_similarity(ga,gb,dim=0));norm=float(torch.linalg.vector_norm(ga))
assert norm>0 and cos<.9999,cos
assert modelhash()==before
res=dict(cpu_pass=True,training=False,official_test_images_read=0,development_images_read=0,
         bank_eligible=sum(fit.values()),eligible_by_eye=fit,real_training_pairs=list(prep),inputs=len(x),
         synthetic_loss=loss,paired_loss=float(a.detach()),independent_loss=float(b.detach()),
         parameter_gradient_norm=norm,parameter_gradient_cosine_vs_independent=cos,unchanged_model_state_sha256=before)
with open('verified_mechanics.json','x') as f:json.dump(res,f,indent=2)
print(json.dumps(res,indent=2))
