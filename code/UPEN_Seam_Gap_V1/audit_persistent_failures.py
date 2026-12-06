"""Post-screen, CPU-only error audit of saved Hann paired outcomes; no model calls."""
import argparse, csv, hashlib, io, json, statistics
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import distance_transform_edt

from evaluate_gap import IDS, MANIFEST_SHA, FINGERPRINT, reconstruct, summarize

METRICS = ('contrast', 'median_edt', 'straightness', 'fov_clearance')
EXPECTED = dict(zip(IDS,[(38,34,4),(36,21,15),(38,29,9),(31,22,9)]))

def outcome_data(path):
    with ZipFile(path) as z:
        names=('paired_results.json','paired_events.csv','drive_gap_manifest.json')
        assert all(z.getinfo(n).file_size < 2_000_000 for n in names)
        report, table, manifest=[z.read(n) for n in names]
    assert hashlib.sha256(manifest).hexdigest()==MANIFEST_SHA
    manifest=json.loads(manifest)
    report=json.loads(report)
    assert report['manifest_sha256']==MANIFEST_SHA
    assert report['protocol_fingerprint']==FINGERPRINT and report['best_epoch']==19
    assert report['checkpoint_sha256']=='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
    assert report['official_test_images_used']==0 and not report['training']
    rows=list(csv.DictReader(io.StringIO(table.decode())))
    tr={'True':True,'False':False}
    events=[]
    paired={}
    keys=set()
    for src in rows:
        i, idx, blend=src['image_id'],int(src['path_index']),src['blend']
        assert i in IDS and blend in ('hann','uniform') and 0<=idx<len(manifest['paths'][i])
        key=(i,idx,blend)
        assert key not in keys
        keys.add(key)
        r=dict(image_id=i,path_index=idx,blend=blend,edge=tr[src['edge']],interior=tr[src['interior']])
        events.append(r)
        if blend=='hann':
            assert r['edge']==r['interior']
            paired[i,idx]=r['edge']
    assert len(events)==286 and len(paired)==143
    assert summarize(events)==report['results']
    for i,(n,c,f) in EXPECTED.items():
        group=[v for (j,_),v in paired.items() if j==i]
        assert len(group)==n and sum(group)==c and len(group)-sum(group)==f
    return manifest,paired,report

def green_contrast(green,fov,vessel_distance,path):
    samples=[]
    for y,x in path:
        t,b=max(0,y-9),min(y+10,green.shape[0])
        l,r=max(0,x-9),min(x+10,green.shape[1])
        yy,xx=np.ogrid[t:b,l:r]
        d2=(yy-y)**2+(xx-x)**2
        bg=(d2>=25)&(d2<=81)&fov[t:b,l:r]&(vessel_distance[t:b,l:r]>=2)
        if bg.sum()>=12:
            samples.append(float(np.median(green[t:b,l:r][bg]))-float(green[y,x]))
    return (statistics.median(samples) if len(samples)>=10 else None),len(samples)

def pair_effect(both,failed,metric,match_width=False):
    diffs=[c[metric]-f[metric] for c in both for f in failed
           if c[metric] is not None and f[metric] is not None and
              (not match_width or round(c['median_edt'],6)==round(f['median_edt'],6))]
    return dict(comparisons=len(diffs),
                probability_connected_higher=(
                    (sum(d>0 for d in diffs)+.5*sum(d==0 for d in diffs))/len(diffs) if diffs else None),
                median_connected_minus_failed=statistics.median(diffs) if diffs else None)

def stat(group,key):
    v=[r[key] for r in group if r[key] is not None]
    return dict(n=len(v),median=statistics.median(v) if v else None,
                q1=float(np.percentile(v,25)) if v else None,q3=float(np.percentile(v,75)) if v else None)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','archive','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args()
    manifest,paired,report=outcome_data(a.archive)
    rows=[]
    with (a.inputs/'patch_index.csv').open(newline='') as f:
        index=[r for r in csv.DictReader(f) if r['split']=='validation_grid']
    for i in IDS:
        with np.load(a.inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            v,f=z['vessel'],z['fov']
        assert all(hashlib.sha256(arr.tobytes()).hexdigest()==manifest['reference_pixel_sha256'][i][key]
                   for key,arr in [('vessel',v),('fov',f)])
        green=reconstruct(a.inputs,i,index,f.shape)[:,:,1]
        fov=f>0
        vessel=(v>0)&fov
        edt=distance_transform_edt(vessel)
        margin=distance_transform_edt(fov)
        clearance=distance_transform_edt(~vessel)
        for idx,event in enumerate(manifest['paths'][i]):
            path=np.asarray(event['path_yx'])
            y,x=path.T
            width=float(np.median(edt[y,x]))
            assert width==event['median_vessel_edt']
            contrast,n=green_contrast(green,fov,clearance,path)
            straight=np.linalg.norm(path[-1]-path[0])/np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
            rows.append(dict(image_id=i,path_index=idx,status='both_connected' if paired[i,idx] else 'both_failed',
                center_y=event['center'][0],center_x=event['center'][1],
                contrast=contrast,valid_contrast_nodes=n,median_edt=width,
                straightness=float(straight),fov_clearance=float(np.median(margin[y,x]))))
    summary={}
    for i in IDS:
        c=[r for r in rows if r['image_id']==i and r['status']=='both_connected']
        f=[r for r in rows if r['image_id']==i and r['status']=='both_failed']
        summary[i]=dict(connected=len(c),failed=len(f),
          metrics={k:dict(connected=stat(c,k),failed=stat(f,k),within_image=pair_effect(c,f,k))
                   for k in METRICS},
          contrast_same_width=pair_effect(c,f,'contrast',True))
    macro={}
    for k in (*METRICS,'contrast_same_width'):
        v=[s['contrast_same_width'] if k=='contrast_same_width' else s['metrics'][k]['within_image']
           for s in summary.values()]
        scores=[d['probability_connected_higher'] for d in v if d['probability_connected_higher'] is not None]
        deltas=[d['median_connected_minus_failed'] for d in v if d['median_connected_minus_failed'] is not None]
        macro[k]=dict(images=len(scores),image_mean_probability_connected_higher=statistics.fmean(scores) if scores else None,
                      images_above_half=sum(s>.5 for s in scores),
                      image_median_of_pair_differences=statistics.median(deltas) if deltas else None)
    data=dict(
        manifest_sha256=MANIFEST_SHA, checkpoint_sha256=report['checkpoint_sha256'],
        source_archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        development_exploratory=True, training=False, prediction_rerun=False, official_test_images=0,
        primary_descriptive_metrics=dict(
          contrast='path median of local green background median minus centerline green (0–255 pixel scale); local radial band 5–9 px, annotated-vessel clearance >=2 px, within FOV; require 12 background pixels at >=10 nodes',
          median_edt='median distance from centerline pixels to foreground-mask boundary proxy; pixels'),
        secondary_metrics=dict(straightness='end-to-end distance divided by path length',
                               fov_clearance='median distance to field-of-view edge in pixels'),
        aggregation='within-image connected-failed comparisons, equal-image summary; metric matching uses identical median EDT to six decimals; no p-values',
        images=summary,macro=macro)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'persistent_failure_audit.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.out/'persistent_failure_audit.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))

if __name__=='__main__':
    main()
