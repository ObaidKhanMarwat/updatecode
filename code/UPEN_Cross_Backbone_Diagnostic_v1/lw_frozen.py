import sys,types,io,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
BASE=Path(__file__).parent
CHECKS={'res_unet_adrian.py':'021f4f37405acf517e247e769dd0a89cf986d66eba733d012027a085617f15cb',
        'get_model.py':'53f79d5275f9d156c64d5fe9f0d6f3af2c33f6110a43533760119e06b30a7d34',
        'lwnet_checkpoint.pth':'91f0cada4b26ece63464b05be60f9b3a51f1bcd1f764081d07d3a35961118de1'}
def initialize():
    import torch
    p=types.ModuleType('models');p.__path__=[]
    sys.modules['models']=p
    for n in ('res_unet_adrian','get_model'):
        q=types.ModuleType('models.'+n);q.__package__='models';sys.modules[q.__name__]=q
        code=(BASE/(n+'.py')).read_bytes();assert hashlib.sha256(code).hexdigest()==CHECKS[n+'.py']
        exec(compile(code,n,'exec'),q.__dict__)
    b=(BASE/'lwnet_checkpoint.pth').read_bytes()
    assert hashlib.sha256(b).hexdigest()==CHECKS['lwnet_checkpoint.pth']
    c=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
    m=sys.modules['models.get_model'].get_arch('wnet')
    m.load_state_dict(c['model_state_dict'],strict=True);m.mode='eval';m.eval()
    assert sum(q.numel() for q in m.parameters())==68482
    return m
def predict(model,rgb,fov):
    import torch
    from skimage.transform import resize
    y,x=np.nonzero(fov)
    t,b,l,r=y.min(),y.max()+1,x.min(),x.max()+1
    im=np.asarray(Image.fromarray(rgb[t:b,l:r]).resize((512,512),Image.Resampling.BILINEAR)).copy()
    x=torch.from_numpy(im).permute(2,0,1)[None].float()/255
    with torch.inference_mode():
        pred=torch.stack([torch.sigmoid(model(x.flip(axes))).flip(axes) for axes in ((),(-1,),(-2,),(-1,-2))]).mean(0)[0,0]
    p=np.zeros(fov.shape,dtype=np.float32)
    p[t:b,l:r]=resize(pred.numpy(),(b-t,r-l),order=3)
    p[~fov]=0
    return p
