"""Fixed inference-only paired tile-edge screen for the DRIVE development split."""
import argparse, csv, hashlib, json, statistics
from pathlib import Path

import numpy as np
from scipy.ndimage import label

MANIFEST_SHA = "fba4e2753f0565e11f4fd80201ab2ce1463711892919d7f8fcb05fb791be4974"
FINGERPRINT = "91403937248807430e2b57cdeba17cd5e6736d3cf1693ec0875ff08e82dcad80"
IDS = ("21", "25", "27", "29")
TILE, STRIDE = 192, 128
BLENDS = ("hann", "uniform")

def reconstruct(inputs, image_id, rows, shape):
    h,w = shape
    out = np.zeros((h,w,3), dtype=np.uint8)
    seen = np.zeros(shape, dtype=bool)
    with np.load(inputs/'validation_grid'/'images'/f'{image_id}.npz', allow_pickle=False) as z:
        tiles = z['arr_0']
    rows = sorted([r for r in rows if r['image_id']==image_id], key=lambda r:int(r['patch_index']))
    assert [int(r["patch_index"]) for r in rows] == list(range(len(tiles)))
    assert tiles.shape == (30,TILE,TILE,3) and tiles.dtype == np.uint8
    for tile,r in zip(tiles,rows):
        y,x = int(r['top']), int(r['left'])
        assert 0 <= y <= h-TILE and 0 <= x <= w-TILE
        region = np.s_[y:y+TILE,x:x+TILE]
        overlap = seen[region]
        assert np.array_equal(out[region][overlap],tile[overlap]), 'RGB mismatch in frozen tiles'
        out[region] = tile
        seen[region] = True
    assert seen.all(), 'Frozen tiles do not cover the reference'
    return out

def lattice(length, phase):
    assert 0 <= phase < STRIDE
    return [s for s in range(phase-2*STRIDE,length,STRIDE) if s+TILE>0]

def infer_layout(rgb, phase, predict):
    h,w = rgb.shape[:2]
    ys,xs = lattice(h,phase[0]),lattice(w,phase[1])
    t,l = -min(0,ys[0]),-min(0,xs[0])
    b,r = max(0,ys[-1]+TILE-h),max(0,xs[-1]+TILE-w)
    pad = np.pad(rgb,((t,b),(l,r),(0,0)),mode='reflect')
    coords = [(y+t,x+l) for y in ys for x in xs]
    win = np.maximum(np.hanning(TILE), .001).astype(np.float32)
    weights = {'hann':np.outer(win,win),'uniform':np.ones((TILE,TILE),dtype=np.float32)}
    sums = {k:np.zeros(pad.shape[:2],np.float32) for k in BLENDS}
    den = {k:np.zeros_like(sums[k]) for k in BLENDS}
    for start in range(0,len(coords),4):
        group = coords[start:start+4]
        imgs = np.stack([pad[y:y+TILE,x:x+TILE] for y,x in group])
        probs = predict(imgs)
        assert probs.shape == (len(group),TILE,TILE) and np.isfinite(probs).all()
        for pred,(y,x) in zip(probs,group):
            roi = np.s_[y:y+TILE,x:x+TILE]
            for kind in BLENDS:
                sums[kind][roi] += pred * weights[kind]
                den[kind][roi] += weights[kind]
    crop = np.s_[t:t+h,l:l+w]
    assert all((den[k][crop]>0).all() for k in BLENDS), 'Uncovered pixels'
    return {k:sums[k][crop]/den[k][crop] for k in BLENDS}

def connected(mask, fov, path):
    path = np.asarray(path)
    limits = [(max(0,a-3),min(n,b+4)) for a,b,n in zip(path.min(0),path.max(0),mask.shape)]
    (top,bot),(left,right) = limits
    y,x = np.ogrid[top:bot,left:right]
    d2 = (y[...,None]-path[:,0])**2 + (x[...,None]-path[:,1])**2
    roi = np.s_[top:bot,left:right]
    local = mask[roi] & fov[roi] & (d2.min(axis=2)<=9)
    labels,_ = label(local,structure=np.ones((3,3),dtype=np.uint8))
    a = set(labels[d2[...,0]<=4].tolist())-{0}
    b = set(labels[d2[...,-1]<=4].tolist())-{0}
    return bool(a & b)

def summarize(events):
    result = {}
    for kind in BLENDS:
        image = {}
        for i in IDS:
            rows = [r for r in events if r['image_id']==i and r['blend']==kind]
            n=len(rows)
            both=sum(r['edge'] and r['interior'] for r in rows)
            edge_only=sum(r['edge'] and not r['interior'] for r in rows)
            interior_only=sum(r['interior'] and not r['edge'] for r in rows)
            image[i]=dict(n=n,both=both,edge_only=edge_only,interior_only=interior_only,
                          neither=n-both-edge_only-interior_only,
                          delta=(interior_only-edge_only)/n if n else None)
        deltas=[v['delta'] for v in image.values() if v['delta'] is not None]
        delta=statistics.fmean(deltas) if deltas else None
        result[kind]=dict(images=image,mean_image_delta=delta,
                          images_positive=sum(d>0 for d in deltas),
                          images_with_at_least_5_paths=sum(v['n']>=5 for v in image.values()))
    h=result['hann']
    result['primary_screen_positive']=bool(h['images_with_at_least_5_paths']>=3
        and h['images_positive']>=3 and h['mean_image_delta']>=.05)
    return result

def test_geometry(inputs, manifest):
    mask=np.zeros((32,32),bool)
    path=np.array([[16,x] for x in range(5,25)])
    mask[16,5:25]=1
    fov=np.ones_like(mask)
    assert connected(mask,fov,path)
    mask[:,14:17]=0
    assert not connected(mask,fov,path)
    rgb=np.zeros((584,565,3),np.uint8)
    for phase in [(0,0),(96,64),(64,96),(32,32)]:
        stitched=infer_layout(rgb,phase,lambda imgs:np.full((len(imgs),TILE,TILE),.75,np.float32))
        assert all(np.allclose(v,.75,atol=1e-6) for v in stitched.values())
    with (inputs/'patch_index.csv').open(newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='validation_grid']
    for i in IDS:
        rgb=reconstruct(inputs,i,rows,(584,565))
        with np.load(inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            vessel,fov=z['vessel'],z['fov']
        for key,channel in [('vessel',vessel),('fov',fov)]:
            assert hashlib.sha256(channel.tobytes()).hexdigest()==manifest['reference_pixel_sha256'][i][key]
        for event in manifest['paths'][i]:
            assert connected(vessel>0,fov>0,event['path_yx']), (i,event)
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','manifest','checkpoint','extensions','out'):
        ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--cpu-check',action='store_true')
    a=ap.parse_args()
    raw=a.manifest.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST_SHA, 'Frozen manifest checksum mismatch'
    manifest=json.loads(raw)
    rows=test_geometry(a.inputs,manifest)
    print('CPU CHECK PASS | reference masks and geometry',flush=True)
    if a.cpu_check:
        return
    import torch
    import causal_conv1d,mamba_ssm
    from input_contract import MODEL, STACK
    from importlib.metadata import version
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve())
               for m in (causal_conv1d,mamba_ssm))
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    model=UPEN_mamba(**MODEL).cuda().eval()
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert state['epoch']==19 and state['fingerprint']==FINGERPRINT, 'Wrong baseline checkpoint'
    model.load_state_dict(state['model'],strict=True)
    del state
    print('CHECKPOINT PASS | epoch 19 | evaluation only',flush=True)

    def predict(imgs):
        x=torch.from_numpy(imgs).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode():
            with torch.autocast('cuda',dtype=torch.float16):
                y=model(x)[0]
            return y[:,0].float().sigmoid().cpu().numpy()

    events=[]
    for i in IDS:
        with np.load(a.inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            fov=z['fov']>0
        rgb=reconstruct(a.inputs,i,rows,fov.shape)
        pairs=manifest['paths'][i]
        phases=sorted({tuple(p[k]) for p in pairs for k in ('edge_phase_yx','interior_phase_yx')})
        maps={phase:infer_layout(rgb,phase,predict) for phase in phases}
        masks={ph:{key:value>.5 for key,value in m.items()} for ph,m in maps.items()}
        del maps
        for idx,p in enumerate(pairs):
            edge,intr=tuple(p['edge_phase_yx']),tuple(p['interior_phase_yx'])
            for key in BLENDS:
                events.append(dict(image_id=i, path_index=idx, blend=key,
                    edge=connected(masks[edge][key],fov,p['path_yx']),
                    interior=connected(masks[intr][key],fov,p['path_yx'])))
        print(f'IMAGE {i} | {len(pairs)} paired segments | {len(phases)} layouts',flush=True)

    result=summarize(events)
    with a.checkpoint.open('rb') as f:
        checkpoint_sha=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(manifest_sha256=MANIFEST_SHA,best_epoch=19,
                checkpoint_sha256=checkpoint_sha, protocol_fingerprint=FINGERPRINT,
                official_test_images_used=0,training=False,development_only=True,results=result)
    with (a.out/'paired_results.json').open('x') as f:
        json.dump(report,f,indent=2)
    with (a.out/'paired_events.csv').open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(events[0]))
        wr.writeheader()
        wr.writerows(events)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    main()
