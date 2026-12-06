"""Freeze independent CHASE_DB1 connectivity sites using both annotators only."""
import argparse,json,hashlib,sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'UPEN_Threshold_V1'),str(here.parent/'UPEN_Seam_Gap_V1')]
from freeze_gap_paths import candidates
from freeze_threshold_pairs import strands
from evaluate_gap import connected
from chase_inputs import Chase,IDS,fov_for,endpoint_supported

PROTOCOL=dict(
  id='CHASE_DB1-frozen-threshold-transfer-v1',
  cohort='all 28 eyes from 14 children; no target training, tuning, or calibration',
  source='DRIVE-trained epoch 19 checkpoint',
  threshold_pair=[.50,.15], blend='normalized separable Hann with 1e-3 1D floor',
  tile=192,stride=128,padding='reflect',resize=False,
  voxel='native pixels; similar pixel widths need not be similar physical vessel calibers',
  fov='largest 4-connected component of max RGB > 16, fill holes; image-only derived',
  positives='same frozen interior-path geometry as on DRIVE; select on observer 1 and require local connectivity for observer 2',
  negatives='nearby parallel strands, supported at endpoints in both masks and disconnected in both local corridors',
  match='one per positive where possible; same eye and interior phase; chord within 4px and width proxy within .75px; closest match; no endpoint reuse and negative centers at least 10px apart',
  connectivity='fixed 3px corridor and 2px endpoint disks; 8-connected; FOV applied',
  reporting='equal weight per child; combine both eyes before within-child ratios; paired child bootstrap, seed 31415, 10000 draws; point estimates descriptive, no clinical claim',
  secondary='whole-image Dice/foreground precision/recall, phase (0,0), both observers separately',
  test_images_DRIVE=0,training=False)

def freeze_eye(args):
    source,checks,i=args
    chase=Chase(source,checks)
    rgb=chase.image(i)
    fov=fov_for(rgb)
    v1,v2=chase.masks(i)
    diag=dict(fov_fraction=float(fov.mean()),observer1_vessel_coverage=float(fov[v1].mean()),
              observer2_vessel_coverage=float(fov[v2].mean()))
    v1,v2=v1&fov,v2&fov
    retrieved=candidates(v1,fov)
    pos=[]
    for p in retrieved:
        if connected(v2,fov,p['path_yx']):
            chord=float(np.linalg.norm(np.subtract(p['path_yx'][0],p['path_yx'][-1])))
            pos.append(dict(path_yx=p['path_yx'], layout_yx=p['interior_phase_yx'],
                            chord=chord,width=p['median_vessel_edt']))
    pool=[]
    for n in strands(v1,fov):
        path=n['path_yx']
        if all(endpoint_supported(v2,p) for p in (path[0],path[-1])) and not connected(v2,fov,path):
            pool.append(n)
    by_phase={}
    for ph in {tuple(p['layout_yx']) for p in pos}:
        by_phase[ph]=[n for n in pool if (r:=(np.array(n['path_yx'])-ph)%128).min()>=67 and r.max()<=124]
    ranked={}
    for j,p in enumerate(pos):
        chord,width=p['chord'],p['width']
        ranked[j]=sorted((n for n in by_phase[tuple(p['layout_yx'])]
                           if abs(chord-n['chord'])<=4 and abs(width-n['width'])<=.75),
                        key=lambda n:(abs(chord-n['chord'])+4*abs(width-n['width']),n['path_yx']))
    used=set();centers=[];neg=[]
    for j in sorted(ranked,key=lambda j:(len(ranked[j]),j)):
        for n in ranked[j]:
            ends={tuple(n['path_yx'][0]),tuple(n['path_yx'][-1])}
            center=np.mean([n['path_yx'][0],n['path_yx'][-1]],axis=0)
            if used&ends or any(np.linalg.norm(center-u)<10 for u in centers):
                continue
            used.update(ends);centers.append(center)
            neg.append(dict(positive_index=j,layout_yx=pos[j]['layout_yx'],**n))
            break
    return i,dict(positive=pos,negative=neg,geometry_audit=diag|dict(
        observer1_candidates=len(retrieved),observer2_agreed=len(pos),agreed_negative_pool=len(pool)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--hashes',type=Path,required=True)
    a=ap.parse_args()
    checks=json.loads(a.hashes.read_text())
    with Pool(4) as p:
        by_eye={}
        for i,events in p.imap(freeze_eye,[(a.archive,checks,i) for i in IDS]):
            print(i,len(events['positive']),len(events['negative']),flush=True)
            by_eye[i]=events
    assert tuple(by_eye)==IDS
    for n in range(1,15):
        pair=[by_eye[f'Image_{n:02}{e}'] for e in 'LR']
        assert sum(len(s['positive']) for s in pair)>0 and sum(len(s['negative']) for s in pair)>0
    raw=(json.dumps(dict(protocol=PROTOCOL,by_eye=by_eye),sort_keys=True,separators=(',',':'))+'\n').encode()
    with a.out.open('xb') as f:f.write(raw)
    print('positive',sum(len(e['positive']) for e in by_eye.values()),
          'negative',sum(len(e['negative']) for e in by_eye.values()))
    print('Manifest SHA256',hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    main()
