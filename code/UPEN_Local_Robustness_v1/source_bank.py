from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import argparse, hashlib, json, time
from PIL import Image
import numpy as np
from ridge_core import diameter,fov_from_image,ridge
from footprint import tiled
RAW='7101e19598e2b7aacdbd5e6e7575057b9154a4aaec043e0f4e28902bf4e2e209'
BEST='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
FP='91403937248807430e2b57cdeba17cd5e6736d3cf1693ec0875ff08e82dcad80'
DEV=(21,25,27,29)
TRAIN=tuple(i for i in range(21,41) if i not in DEV)
MAG=1.6
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def names(i):return (f'training/images/{i}_training.tif',f'training/1st_manual/{i}_manual1.gif',f'training/mask/{i}_training_mask.gif')
def load(z,i):
    with Image.open(BytesIO(z.read(names(i)[0]))) as im:
        rgb=np.array(im.convert('RGB'))
    def mask(n):
        with Image.open(BytesIO(z.read(n))) as im:return np.array(im.convert('L'))>127
    ref,fov=map(mask,names(i)[1:])
    assert rgb.shape==(584,565,3) and ref.shape==fov.shape==rgb.shape[:2]
    assert .05<(ref&fov).sum()/fov.sum()<.3 and .5<fov.mean()<.95,i
    return rgb,ref,fov
def shape_for(shape,s):return tuple(int(round(k*s)) for k in shape)
def scales(rgb,source):
    f=fov_from_image(rgb)
    a=source['diameter']/diameter(f)
    return np.clip(np.array([.8,1.])*a,.45,1.35).tolist()
def main():
    ap=argparse.ArgumentParser()
    for k in ['archive','checkpoint','extensions','out']:ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    assert sha(a.archive)==RAW and sha(a.checkpoint)==BEST
    source=json.loads(Path(__file__).with_name('source_reference.json').read_text())
    import torch
    import torch.nn.functional as F
    import mamba_ssm,causal_conv1d
    from importlib.metadata import version
    from input_contract import STACK,MODEL
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve()) for m in [mamba_ssm,causal_conv1d])
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    assert torch.cuda.mem_get_info()[0]>6*2**30
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
    model=UPEN_mamba(**MODEL).cuda().eval().requires_grad_(False)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ck['epoch']==19 and ck['fingerprint']==FP
    model.load_state_dict(ck['model'],strict=True);del ck
    def pred(x):
        t=torch.from_numpy(x).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            return model(t)[0][:,0].float().sigmoid().cpu().numpy()
    def sample(rgb,hw):
        t=torch.from_numpy(rgb).permute(2,0,1)[None].float()
        y=F.interpolate(t,hw,mode='bilinear',align_corners=False,antialias=hw[0]<t.shape[-2])
        return y[0].permute(1,2,0).round().clamp(0,255).byte().contiguous().numpy()
    def align(m,hw):
        if m.shape==hw:return m
        return F.interpolate(torch.from_numpy(m)[None,None],hw,mode='bilinear',align_corners=False)[0,0].numpy()
    rows=[]
    with ZipFile(a.archive) as z:
        assert set(n for n in z.namelist() if not n.endswith('/'))=={n for i in range(21,41) for n in names(i)}
        for i in TRAIN+DEV:
            start=time.monotonic()
            img,y,f=load(z,i);hw=y.shape
            factors=scales(img,source)
            pair=[img,sample(img,shape_for(hw,MAG))]
            arrays=[]
            native_shape=[]
            for obs in pair:
                native_shape.append(list(obs.shape[:2]))
                for factor in factors:
                    n=shape_for(obs.shape[:2],factor)
                    image=sample(obs,n)
                    p,tiles=tiled(image,192,pred,4)
                    m=align(p,hw)
                    assert m.shape==hw and np.isfinite(m).all() and 0<=m.min()<=m.max()<=1
                    arrays.append(m)
            bank=np.stack(arrays).reshape(2,2,*hw)
            assert native_shape[1][0]>native_shape[0][0]*1.59
            disagreement=[float(np.mean((b[0,f]>.5)!=(b[1,f]>.5))) for b in bank]
            delta=float(np.abs(bank[0,0,f]-bank[1,0,f]).mean())
            if not rows:
                assert delta>.005 and max(disagreement)>.001, (delta,disagreement)
                print('FIRST-EYE GPU PASS | scale contrast nonzero | no fitting',flush=True)
            dest=a.out/f'eye_{i}.npz'
            with dest.open('xb') as w:np.savez_compressed(w,probs=bank.astype(np.float16))
            r=dict(id=i,split='fit' if i in TRAIN else 'development',shape=list(hw),camera_shapes=native_shape,
                   scales=factors,prediction_disagreement=disagreement,paired_response_change=delta,file=dest.name,sha256=sha(dest),
                   seconds=round(time.monotonic()-start,3))
            rows.append(r)
            print(r,flush=True)
    torch.cuda.synchronize()
    out=dict(stage='prediction feature bank only',fit_ids=list(TRAIN),development_ids=list(DEV),eyes=rows,
      raw_sha256=RAW,checkpoint_sha256=BEST,protocol_fingerprint=FP,magnification=MAG,map_axes=['camera_transform','inference_scale','y','x'],
      half_precision_cache=True,model_weights_changed=False,fitting=False,official_test_images_used=0,external_images_used=0,
      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,gpu=torch.cuda.get_device_name(0))
    with (a.out/'bank_manifest.json').open('x') as f:json.dump(out,f,indent=2)
    print('FEATURE BANK COMPLETE | 16 fit + 4 separate development eyes | no fitting or test images',flush=True)
if __name__=='__main__':main()
