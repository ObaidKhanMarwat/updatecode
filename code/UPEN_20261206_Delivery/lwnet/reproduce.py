"""Independent rerun of frozen Little W-Net on CHASE_DB1. No training or testing outside CHASE."""
import sys,io,json,hashlib,types,urllib.request,concurrent.futures,statistics,time,argparse
from pathlib import Path
import numpy as np
import scipy
from PIL import Image
import torch
from skimage.transform import resize
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'analysis'/'dependencies'
sys.path[:0]=[str(p) for p in SRC.iterdir() if p.is_dir()]
from chase_inputs import Chase,IDS,fov_for
from chase_mechanism import four_masks,MODES
from evaluate_chase import metric,verify_sites
from evaluate_gap import connected

REV='ce72ddabcf5fc9af14197ac0d43bd29000b17df2'
FILES=['models/res_unet_adrian.py','models/get_model.py','experiments/wnet_drive/model_checkpoint.pth','experiments/wnet_drive/config.cfg','LICENSE']
CHECKPOINT='91f0cada4b26ece63464b05be60f9b3a51f1bcd1f764081d07d3a35961118de1'
MANIFEST='07ea4d2a707aa66f6342d656ed9b2d4a49d510cd948b7258694b165994bd7829'
ALL=(*MODES,'author_default_04196')
def digest(b):return hashlib.sha256(b).hexdigest()
def fetch(path):
    file=HERE/'upstream'/path
    if file.exists():return path,file.read_bytes()
    url='https://raw.githubusercontent.com/agaldran/lwnet/'+REV+'/'+path
    with urllib.request.urlopen(url,timeout=35) as f:return path,f.read(5_000_000)
def predict(model,rgb,fov):
    y,x=np.nonzero(fov)
    t,b,l,r=y.min(),y.max()+1,x.min(),x.max()+1
    im=np.asarray(Image.fromarray(rgb[t:b,l:r]).resize((512,512),Image.Resampling.BILINEAR)).copy()
    x=torch.from_numpy(im).permute(2,0,1)[None].float()/255
    with torch.inference_mode():
        pred=torch.stack([torch.sigmoid(model(x.flip(axes))).flip(axes) for axes in ((),(-1,),(-2,),(-1,-2))]).mean(0)[0,0]
    p=np.zeros(fov.shape,dtype=np.float32)
    p[t:b,l:r]=resize(pred.numpy(),(b-t,r-l),order=3)
    p[~fov]=0
    assert np.all(np.isfinite(p)) and 0<=p.min()<=p.max()<=1 and p.shape==fov.shape
    return p

def summarize(records):
    out={}; base_children=None
    rng=np.random.default_rng(42)
    resamples=rng.integers(0,14,size=(10000,14))
    for k in ALL:
        eye_rows=[r[k] for r in records]
        result={j:sum(r[j] for r in eye_rows) for j in ('connected','positive_total','new_joins_vs_050','checks_joined','negative_total')}
        children=[]
        for i in range(0,len(eye_rows),2):
            unit=eye_rows[i:i+2]
            children.append({'connectivity':sum(r['connected'] for r in unit)/sum(r['positive_total'] for r in unit),
              **{f'{o}_{m}':statistics.fmean(r[o][m] for r in unit) for o in ('observer1','observer2') for m in ('dice','recall','precision')}})
        result.update({m:statistics.fmean(r[m] for r in children) for m in children[0]})
        if k=='high_050':base_children=children
        result['paired_difference_pp']={}
        for m in children[0]:
            v=100*(np.array([r[m] for r in children])-np.array([r[m] for r in base_children]))
            result['paired_difference_pp'][m]=[float(v.mean()),*np.quantile(v[resamples].mean(1),[.025,.975]).tolist()]
        out[k]=result
    return out

def main(args):
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:raw=dict(pool.map(fetch,FILES))
    hashes={p:digest(raw[p]) for p in FILES}
    assert hashes[FILES[2]]==CHECKPOINT
    pins=json.loads((HERE/'source_checksums.json').read_text())
    assert pins==hashes
    print('provenance:',REV,hashes,flush=True)
    package=types.ModuleType('models')
    package.__path__=[]
    sys.modules['models']=package
    for m in ('res_unet_adrian','get_model'):
        name='models.'+m
        mod=types.ModuleType(name);mod.__package__='models';sys.modules[name]=mod
        exec(compile(raw['models/'+m+'.py'],name,'exec'),mod.__dict__)
    assert 'MIT License' in raw['LICENSE'].decode()
    assert json.loads(raw[FILES[3]])['csv_train']=='data/DRIVE/train.csv'
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ck=torch.load(io.BytesIO(raw[FILES[2]]),map_location='cpu',weights_only=True)
    model=sys.modules['models.get_model'].get_arch('wnet')
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.mode='eval'; model.eval()
    params=sum(p.numel() for p in model.parameters())
    print('model:',torch.__version__,np.__version__,scipy.__version__,'params',params,flush=True)
    ds=Chase(args.dataset,json.loads((HERE/'chase_member_sha256.json').read_text()))
    man=(HERE/'chase_paths_frozen.json').read_bytes()
    assert digest(man)==MANIFEST
    manifest=json.loads(man);verify_sites(ds,manifest)
    records=[];details=[];times=[]
    for eye in IDS:
        t=time.monotonic()
        rgb=ds.image(eye);fov=fov_for(rgb);ref=[v&fov for v in ds.masks(eye)]
        p=predict(model,rgb,fov)
        masks=dict(zip(MODES,four_masks(p,fov)))
        masks['author_default_04196']=(p>.4196)&fov
        m=manifest['by_eye'][eye];out={}
        for k,mask in masks.items():
            status={j:[connected(mask,fov,s['path_yx']) for s in m[j]] for j in ('positive','negative')}
            if k=='high_050':base_neg=status['negative']
            details.extend(dict(eye=eye,method=k,kind=j,path_index=i,connected=int(v)) for j,vals in status.items() for i,v in enumerate(vals))
            out[k]=dict(connected=sum(status['positive']),positive_total=len(m['positive']),
                new_joins_vs_050=sum(v and not b for v,b in zip(status['negative'],base_neg)),
                checks_joined=sum(status['negative']),negative_total=len(m['negative']),
                **{f'observer{i+1}':metric(mask,ref[i],fov) for i in range(2)})
        records.append(dict(eye=eye,**out));times.append(time.monotonic()-t)
        print(eye,round(times[-1],2),[(k,r['connected'],r['new_joins_vs_050']) for k,r in out.items()],flush=True)
    summary=summarize(records);print('RESULTS',json.dumps(summary,indent=2),flush=True)
    r=dict(version={k:str(v) for k,v in dict(torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__).items()},
           checkpoint_revision=REV,checkpoint_sha256=CHECKPOINT,manifest_sha256=MANIFEST,source_checksums=hashes,parameters=params,
           seconds_per_eye=times,preprocessing='FOV bounding crop, PIL RGB bilinear 512-square, RGB /255, four flips, cubic map resize, same image-only FOV',
           training=False,scope='CHASE exploratory, Little W-Net released checkpoint trained on DRIVE',
           summary=summary,eyes=records,paths=details)
    with Path(args.out).open('x') as f:json.dump(r,f,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
