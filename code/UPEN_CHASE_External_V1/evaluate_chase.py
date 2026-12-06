"""Evaluate the frozen DRIVE model on CHASE_DB1 without tuning or training."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
import numpy as np

from chase_inputs import Chase,ARCHIVE_HASH,IDS,fov_for,endpoint_supported
from evaluate_gap import connected,infer_layout,FINGERPRINT
from evaluate_threshold import CHECKPOINT_SHA

def metric(mask,vessel,fov):
    tp=int((mask&vessel&fov).sum())
    fp=int((mask&~vessel&fov).sum())
    fn=int((~mask&vessel&fov).sum())
    return dict(dice=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn),false_positive_pixels=fp, false_negative_pixels=fn)

def verify_sites(chase,manifest):
    for i in IDS:
        site=manifest['by_eye'][i]
        fov=fov_for(chase.image(i))
        v1,v2=[v&fov for v in chase.masks(i)]
        for kind in ('positive','negative'):
            for p in site[kind]:
                path=p['path_yx']
                box=(np.asarray(path)-p['layout_yx'])%128
                assert box.min()>=67 and box.max()<=124
                for vessel in (v1,v2):
                    assert connected(vessel,fov,path)==(kind=='positive')
                    assert all(endpoint_supported(vessel,x) for x in (path[0],path[-1]))
        assert len({n['positive_index'] for n in site['negative']})==len(site['negative'])
        for n in site['negative']:
            assert n['layout_yx']==site['positive'][n['positive_index']]['layout_yx']

def eye_score(chase,i,site,predict):
    rgb=chase.image(i);fov=fov_for(rgb)
    v1,v2=chase.masks(i)
    ref_phase=(0,0)
    phases=sorted({ref_phase}|{tuple(e['layout_yx']) for k in ('positive','negative') for e in site[k]})
    maps={p:infer_layout(rgb,p,predict)['hann'] for p in phases}
    art={phase:((p>.50)&fov,(p>.15)&fov) for phase,p in maps.items()}
    paths=[]
    for kind in ('positive','negative'):
        for idx,p in enumerate(site[kind]):
            phase=tuple(p['layout_yx'])
            old,new=(connected(m,fov,p['path_yx']) for m in art[phase])
            assert not old or new
            paths.append(dict(eye=i,child=i[6:8],kind=kind,path_index=idx,
                              connected_050=old,connected_015=new))
    p=[r for r in paths if r['kind']=='positive']
    n=[r for r in paths if r['kind']=='negative']
    pair_p=[p[r['positive_index']] for r in site['negative']]
    ref={str(t):{'observer1':metric(mask,v1,fov),'observer2':metric(mask,v2,fov)}
         for t,mask in zip((.50,.15),art[ref_phase])}
    def recap(items):
        return dict(n=len(items),at_050=sum(r['connected_050'] for r in items),
                    at_015=sum(r['connected_015'] for r in items),
                    added=sum(not r['connected_050'] and r['connected_015'] for r in items))
    return dict(eye=i,child=i[6:8],positives=recap(p),matched_positives=recap(pair_p),
                negatives=recap(n),pixel_metrics=ref,layouts=len(phases)),paths

def paired(values):
    vals=np.asarray(values,dtype=float)
    if not len(vals):
        return dict(children=0,estimate=None,interval_95=None)
    rng=np.random.default_rng(31415)
    means=rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
    return dict(children=len(vals),estimate=float(vals.mean()),
        interval_95=[float(q) for q in np.quantile(means,[.025,.975])])

def aggregate(eyes):
    children=[]
    for j in range(1,15):
        i=f'{j:02}'
        rows=[e for e in eyes if e['child']==i]
        assert len(rows)==2
        group=dict(child=i)
        for k in ('positives','matched_positives','negatives'):
            group[k]={key:sum(r[k][key] for r in rows) for key in ('n','at_050','at_015','added')}
        group['pixel_metrics']={
            th:{ob:{k:statistics.fmean(r['pixel_metrics'][th][ob][k] for r in rows)
                    for k in ('dice','recall','precision','false_positive_pixels','false_negative_pixels')}
                for ob in ('observer1','observer2')}
            for th in ('0.5','0.15')}
        children.append(group)
    comparisons={}
    for k in ('positives','matched_positives','negatives'):
        values=[c[k] for c in children]
        pooled={key:sum(r[key] for r in values) for key in ('n','at_050','at_015','added')}
        comp={**pooled,'children_with_new':sum(r['added']>0 for r in values),
            'mean_child_delta_percentage_points':paired([100*r['added']/r['n'] for r in values if r['n']])}
        if k!='negatives':
            eligible=[r for r in values if r['n']>r['at_050']]
            comp.update(missed_at_050=pooled['n']-pooled['at_050'],
                mean_child_fraction_of_prior_misses_recovered_percent=paired(
                    [100*r['added']/(r['n']-r['at_050']) for r in eligible]))
        comparisons[k]=comp
    pixels={}
    for ob in ('observer1','observer2'):
        pixels[ob]={}
        for m in ('dice','recall','precision'):
            hi=[c['pixel_metrics']['0.5'][ob][m] for c in children]
            lo=[c['pixel_metrics']['0.15'][ob][m] for c in children]
            pixels[ob][m]=dict(at_050=statistics.fmean(hi),at_015=statistics.fmean(lo),
                                delta_pp=paired([100*(b-a) for a,b in zip(hi,lo)]))
    return dict(connectivity=comparisons,pixels=pixels),children

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('dataset','members','manifest','checkpoint','extensions','out'):
        ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--manifest-sha',required=True)
    ap.add_argument('--cpu-check',action='store_true')
    a=ap.parse_args()
    raw=a.manifest.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==a.manifest_sha
    manifest=json.loads(raw)
    assert manifest['protocol']['threshold_pair']==[.50,.15]
    assert set(manifest['by_eye'])==set(IDS)
    chase=Chase(a.dataset,json.loads(a.members.read_text()))
    verify_sites(chase,manifest)
    print('CPU CHECK PASS | exact CHASE assets | 28 eyes | 14 children | both observers',flush=True)
    if a.cpu_check:
        return
    with a.checkpoint.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==CHECKPOINT_SHA, 'Wrong saved model file'
    import torch
    import causal_conv1d,mamba_ssm
    from input_contract import MODEL,STACK
    from importlib.metadata import version
    from upen_compat.UPEN_net_model import UPEN_mamba
    assert all(version(k)==v for k,v in STACK.items())
    assert all(Path(m.__file__).resolve().is_relative_to(a.extensions.resolve())
               for m in (causal_conv1d,mamba_ssm))
    assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
    model=UPEN_mamba(**MODEL).cuda().eval()
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==19 and checkpoint['fingerprint']==FINGERPRINT
    model.load_state_dict(checkpoint['model'],strict=True)
    del checkpoint

    def predict(imgs):
        x=torch.from_numpy(imgs).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode():
            with torch.autocast('cuda',dtype=torch.float16):
                y=model(x)[0]
            return y[:,0].float().sigmoid().cpu().numpy()

    eyes=[];paths=[]
    for i in IDS:
        row,rr=eye_score(chase,i,manifest['by_eye'][i],predict)
        with (a.out/f'{i}_partial.json').open('x') as f:
            json.dump(dict(summary=row,paths=rr),f)
        eyes.append(row);paths.extend(rr)
        print(f"{i} | {row['layouts']} layouts | {row['positives']['added']} recovered | "
              f"{row['negatives']['added']} new reference false joins",flush=True)
    assert len(eyes)==28
    summary,children=aggregate(eyes)
    report=dict(checkpoint_sha256=CHECKPOINT_SHA,chase_release_sha256=ARCHIVE_HASH,
                dataset_input_kind=('zip' if a.dataset.is_file() else 'unpacked_verified_members'),
                threshold_pair=[.50,.15],manifest_sha256=a.manifest_sha,
                protocol_fingerprint=FINGERPRINT,best_epoch=19,training=False,refit_threshold=False,
                drive_official_test_images=0,chase_eyes=28,chase_children=14,
                children=children,eyes=eyes,summary=summary)
    with (a.out/'chase_threshold_results.json').open('x') as f:
        json.dump(report,f,indent=2)
    with (a.out/'chase_threshold_paths.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paths[0]))
        writer.writeheader();writer.writerows(paths)
    print('CHASE_DB1 THRESHOLD SUMMARY',flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print('COMPLETE | 28 eyes, 14 children | fixed thresholds | no training',flush=True)

if __name__=='__main__':
    main()
