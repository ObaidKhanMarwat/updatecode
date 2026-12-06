"""Select reference-defined hard negative pairs before any new predictions."""
import argparse, json, hashlib, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'UPEN_Seam_Gap_V1'))
from freeze_gap_paths import thin, NEIGHBORS
from evaluate_gap import IDS, connected, MANIFEST_SHA
from audit_persistent_failures import outcome_data

THRESHOLDS=(.50,.45,.40,.35,.30,.25,.20,.15,.10)
PROTOCOL=dict(scope='exploratory development only', input='Hann, identical checkpoint and tiling',
 thresholds=THRESHOLDS, methods=('global','hysteresis_high_0.50'),
 gate=dict(min_rescued=10, min_images_with_rescues=3, min_original_failures_matched=37,
        max_new_reference_false_bridges=0, max_mean_dice_decrease=.01),
 sensitivity='recover historical Hann failures in the interior view, verify original 0.50 two-view outcomes first',
 negative='nearby parallel strands with approximately transverse chord, no reference connection within a 3-pixel corridor; not expert-adjudicated',
 matching='same image and interior grid phase, chord length within 4 px, annotation EDT proxy within 0.75 px; closest by length plus four times width distance; pair failures first; do not reuse negative endpoints or locations within 10 px',
 metrics_layout='phase (0,0) Hann, mean FOV Dice; exploratory only')

def strands(vessel,fov):
    s=thin(vessel & fov)
    coords=set(map(tuple,np.argwhere(s).tolist()))
    graph = {(y,x):[(y+dy,x+dx) for dy,dx in NEIGHBORS
             if (y+dy,x+dx) in coords and
             not (dy and dx and ((y+dy,x) in coords or (y,x+dx) in coords))]
             for y,x in coords}
    edt=distance_transform_edt(vessel & fov)
    bg=distance_transform_edt(~vessel)
    fov_margin=distance_transform_edt(fov)
    pts=[]; tangents=[]
    for p in sorted(coords):
        if sum(p)%3 or len(graph[p])!=2 or edt[p]>2.5 or fov_margin[p]<12:
            continue
        directions=[]
        for q in graph[p]:
            prev,cur=p,q
            for _ in range(2):
                nxt=[n for n in graph[cur] if n!=prev]
                if len(graph[cur])!=2 or len(nxt)!=1:
                    break
                prev,cur=cur,nxt[0]
            else:
                directions.append(cur)
        if len(directions)==2:
            vec=np.subtract(directions[1],directions[0]); norm=np.linalg.norm(vec)
            if norm>0:
                pts.append(p);tangents.append(vec/norm)
    pts=np.array(pts); tangents=np.array(tangents)
    js=cKDTree(pts).query_pairs(27,output_type='ndarray')
    runs=[]
    for a,b in js:
        p,q=pts[a],pts[b]
        v=q-p; length=float(np.linalg.norm(v))
        if length<9:
            continue
        v=v/length
        if abs(tangents[a] @ tangents[b])<.80 or max(abs(tangents[a] @ v),abs(tangents[b] @ v))>.55:
            continue
        # Lexical order aligns with the sorted strand endpoints, except within a row.
        # Keep the actual p-to-q order for the endpoint-disk scorer.
        pix=[]
        for u in np.rint(np.linspace(p,q,int(np.ceil(length))*2+1)).astype(int).tolist():
            if not pix or u!=pix[-1]:
                pix.append(u)
        path=np.array(pix)
        yy,xx=path.T
        if fov_margin[yy,xx].min()<12 or np.sum(bg[yy,xx]>=2)<3:
            continue
        if connected(vessel,fov,path):
            continue
        runs.append(dict(path_yx=pix, chord=length, width=float(np.median([edt[tuple(p)],edt[tuple(q)]]))))
    return sorted(runs,key=lambda e:e['path_yx'])

def match(manifest,outcomes,inputs):
    matches={i:[] for i in IDS}; pool_counts={}
    for i in IDS:
        with np.load(inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            v,f=z['vessel'],z['fov']
        assert all(hashlib.sha256(m.tobytes()).hexdigest()==manifest['reference_pixel_sha256'][i][key]
                   for key,m in [('vessel',v),('fov',f)])
        pool=strands(v>0,f>0)
        pool_counts[i]=len(pool)
        proposals=manifest['paths'][i]
        phases={tuple(p['interior_phase_yx']) for p in proposals}
        by_phase={}
        for ph in phases:
            by_phase[ph]=[]
            for n in pool:
                xy=(np.array(n['path_yx'])-ph)%128
                if xy.min()>=67 and xy.max()<=124:
                    by_phase[ph].append(n)
        ranked={}
        for idx,p in enumerate(proposals):
            chord=float(np.linalg.norm(np.subtract(p['path_yx'][0],p['path_yx'][-1])))
            width=p['median_vessel_edt']; ph=tuple(p['interior_phase_yx'])
            ranked[idx]=sorted(
                (n for n in by_phase[ph] if abs(chord-n['chord'])<=4 and abs(width-n['width'])<=.75),
                key=lambda n:(abs(chord-n['chord'])+4*abs(width-n['width']),n['path_yx']))
        used_endpoints=set();centers=[]
        for idx in sorted(ranked,key=lambda j:(outcomes[i,j],len(ranked[j]),j)):
            for n in ranked[idx]:
                endpoints={tuple(n['path_yx'][0]),tuple(n['path_yx'][-1])}
                center=np.mean([n['path_yx'][0],n['path_yx'][-1]],axis=0)
                if endpoints&used_endpoints or any(np.linalg.norm(center-u)<10 for u in centers):
                    continue
                used_endpoints.update(endpoints)
                centers.append(center)
                matches[i].append(dict(path_index=idx, historic_connected=outcomes[i,idx],
                        layout_yx=proposals[idx]['interior_phase_yx'],**n))
                break
    return matches,pool_counts

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','archive','out'):
        ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args()
    manifest,outcomes,_=outcome_data(a.archive)
    matches,counts=match(manifest,outcomes,a.inputs)
    result=dict(manifest_sha256=MANIFEST_SHA,protocol=PROTOCOL,negative_pairs=matches,
                 reference_pool_counts=counts,
                 historic_hann={i:[outcomes[i,j] for j in range(len(manifest['paths'][i]))] for i in IDS})
    raw=(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()
    with a.out.open('xb') as f:
        f.write(raw)
    for i in IDS:
        print(i,'pool',counts[i],'matched',len(matches[i]),'failure matches',
              sum(not n['historic_connected'] for n in matches[i]),flush=True)
    print('Threshold manifest SHA256:',hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    main()
