"""Run a frozen threshold/hysteresis sweep on the saved epoch 19 baseline."""
import argparse, csv, hashlib, json, statistics
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from evaluate_gap import (IDS, FINGERPRINT, MANIFEST_SHA, test_geometry, connected,
                          reconstruct, infer_layout)

THRESHOLD_SHA='0a82a5bff2579d85007758164712f24bd641dc06b837b0a44fa7c447e3dba86a'
CHECKPOINT_SHA='e69e4c454e0ac8b76b184745d43baa68f5d34977f9a0a7497c52ef5f014ae633'
RULES=('global','hysteresis_high_0.50')

def masks(prob,fov,threshold):
    lo=(prob>threshold)&fov
    if threshold==.50:
        return lo,lo
    lab,n=label(lo,structure=np.ones((3,3),dtype=bool))
    kept=np.zeros(n+1,dtype=bool)
    kept[np.unique(lab[(prob>.50)&fov])]=True
    kept[0]=False
    return lo,kept[lab]

def verify(inputs,pos,sweep):
    rows=test_geometry(inputs,pos)
    counts={}
    for i in IDS:
        with np.load(inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            vessel,fov=z['vessel']>0,z['fov']>0
        neg=sweep['negative_pairs'][i]
        assert len(sweep['historic_hann'][i])==len(pos['paths'][i])
        assert len({n['path_index'] for n in neg})==len(neg)
        for n in neg:
            p=pos['paths'][i][n['path_index']]
            assert n['historic_connected']==sweep['historic_hann'][i][n['path_index']]
            assert n['layout_yx']==p['interior_phase_yx']
            pts=np.asarray(n['path_yx'])
            roi=(pts-n['layout_yx'])%128
            assert roi.min()>=67 and roi.max()<=124
            assert not connected(vessel,fov,pts)
            assert all(vessel[tuple(pt)] for pt in (pts[0],pts[-1]))
        counts[i]=dict(negatives=len(neg),matched_failures=sum(not n['historic_connected'] for n in neg),
                       prior_failures=sweep['historic_hann'][i].count(False))
    assert sum(c['negatives'] for c in counts.values())==141
    assert sum(c['matched_failures'] for c in counts.values())==37
    test=np.zeros((12,12),np.float32); test[2,2:6]=[.9,.41,.4,.05]; test[8,2:6]=.4
    lo,hi=masks(test,np.ones_like(test,bool),.35)
    assert lo.sum()==7 and hi.sum()==3 and not hi[8,3]
    return rows,counts

def score_ref(mask,ref,fov):
    tp=int(np.count_nonzero(mask&ref))
    fp=int(np.count_nonzero(mask&~ref&fov))
    fn=int(np.count_nonzero(~mask&ref&fov))
    return dict(dice=2*tp/(2*tp+fp+fn),fp_pixels=fp,tp_pixels=tp,fn_pixels=fn)

def score_grid(raw,baseline_dice,counts):
    table=[]
    for mode in RULES:
        for threshold,by_image in raw[mode].items():
            images={}
            for i,v in by_image.items():
                p=v['positive']
                n=v['negative']
                rescued=sum(val and not origin for origin,val in p)
                initial=sum(n0 for n0,_ in n)
                added=sum((not n0) and n1 for n0,n1 in n)
                dice=v['ref']['dice']
                images[i]=dict(rescued=rescued,new_bridges=added,baseline_bridges=initial,
                    reference_dice=dice,dice_change=dice-baseline_dice[i],
                    reference_fp_pixels=v['ref']['fp_pixels'],**counts[i])
            rescued=sum(v['rescued'] for v in images.values())
            added=sum(v['new_bridges'] for v in images.values())
            support=sum(v['rescued']>0 for v in images.values())
            drop=statistics.fmean(v['dice_change'] for v in images.values())
            table.append(dict(method=mode,threshold=threshold,rescued=rescued,
                              positive_images=support,new_bridges=added,
                              already_bridged=sum(v['baseline_bridges'] for v in images.values()),
                              mean_dice_change=drop,images=images,
                              screen_pass=rescued>=10 and support>=3 and added==0 and drop>=-.01))
    return table

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','positive','threshold','checkpoint','extensions','out'):
        ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--cpu-check',action='store_true')
    a=ap.parse_args()
    bpos,bsweep=a.positive.read_bytes(),a.threshold.read_bytes()
    assert hashlib.sha256(bpos).hexdigest()==MANIFEST_SHA
    assert hashlib.sha256(bsweep).hexdigest()==THRESHOLD_SHA
    pos,sweep=json.loads(bpos),json.loads(bsweep)
    rows,counts=verify(a.inputs,pos,sweep)
    print('CPU CHECK PASS | 143 vessel paths, 141 reference-defined negatives, 37 matched failures',flush=True)
    if a.cpu_check:
        return
    with a.checkpoint.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==CHECKPOINT_SHA,'Model file checksum mismatch'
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
    assert state['epoch']==19 and state['fingerprint']==FINGERPRINT
    model.load_state_dict(state['model'],strict=True)
    del state

    def predict(imgs):
        x=torch.from_numpy(imgs).permute(0,3,1,2).cuda().float()/255
        with torch.inference_mode():
            with torch.autocast('cuda',dtype=torch.float16):
                y=model(x)[0]
            return y[:,0].float().sigmoid().cpu().numpy()

    thresholds=sweep['protocol']['thresholds']
    raw={m:{t:{} for t in thresholds} for m in RULES}
    baseline={}
    per_path=[]
    mismatch=[]
    for i in IDS:
        with np.load(a.inputs/'validation_grid'/f'{i}_full_reference.npz',allow_pickle=False) as z:
            fov=z['fov']>0; vessel=(z['vessel']>0)&fov
        rgb=reconstruct(a.inputs,i,rows,fov.shape)
        pair=pos['paths'][i]
        ref_phase=(0,0)
        phases=sorted({ref_phase}|{tuple(p[k]) for p in pair for k in ('edge_phase_yx','interior_phase_yx')})
        probs={phase:infer_layout(rgb,phase,predict)['hann'] for phase in phases}
        previous=sweep['historic_hann'][i]
        at_50={phase:(pr>.5)&fov for phase,pr in probs.items()}
        for j,p in enumerate(pair):
            for view in ('edge_phase_yx','interior_phase_yx'):
                got=connected(at_50[tuple(p[view])],fov,p['path_yx'])
                if got!=previous[j]:
                    mismatch.append((i,j,view,got,previous[j]))
        if mismatch:
            raise RuntimeError('Original 0.50 anchor did not reproduce; do not interpret sweep: '+repr(mismatch))
        baseline[i]=score_ref(at_50[ref_phase],vessel,fov)['dice']
        neg=sweep['negative_pairs'][i]
        neg_base=[connected(at_50[tuple(n['layout_yx'])],fov,n['path_yx']) for n in neg]
        eval_phases=sorted({ref_phase}|{tuple(p['interior_phase_yx']) for p in pair})
        for th in thresholds:
            built={ph:masks(probs[ph],fov,th) for ph in eval_phases}
            for method_idx,mode in enumerate(RULES):
                positives=[];negatives=[]
                for j,p in enumerate(pair):
                    rec=connected(built[tuple(p['interior_phase_yx'])][method_idx],fov,p['path_yx'])
                    positives.append((previous[j],rec))
                    per_path.append(dict(image_id=i,path_index=j,kind='true_path',method=mode,
                        threshold=th,connected_at_050=previous[j],connected=rec))
                for j,n in enumerate(neg):
                    rec=connected(built[tuple(n['layout_yx'])][method_idx],fov,n['path_yx'])
                    negatives.append((neg_base[j],rec))
                    per_path.append(dict(image_id=i,path_index=n['path_index'],kind='reference_negative',
                        method=mode,threshold=th,connected_at_050=neg_base[j],connected=rec))
                assert all((not base) or now for base,now in positives+negatives)
                raw[mode][th][i]=dict(positive=positives,negative=negatives,
                        ref=score_ref(built[ref_phase][method_idx],vessel,fov))
        np.savez_compressed(a.out/f'hann_probability_{i}.npz',
                            **{f'y{y}_x{x}':p for (y,x),p in probs.items()})
        print('IMAGE',i,'| 0.50 anchor reproduced | probability maps and sweep computed',flush=True)
    results=score_grid(raw,baseline,counts)
    report=dict(checkpoint_sha256=CHECKPOINT_SHA,best_epoch=19,official_test_images_used=0,
                training=False,development_only=True,anchor_pairs_reproduced=143,
                positive_manifest_sha256=MANIFEST_SHA,threshold_manifest_sha256=THRESHOLD_SHA,
                matches=counts,baseline_phase00_dice=baseline,results=results)
    with (a.out/'threshold_results.json').open('x') as f:
        json.dump(report,f,indent=2)
    with (a.out/'threshold_paths.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(per_path[0]))
        writer.writeheader();writer.writerows(per_path)
    print('Method | low threshold | recovered of 37 | new false joins of 141 | mean Dice change (pp) | screen',flush=True)
    for r in results:
        print(f"{r['method']} | {r['threshold']:.2f} | {r['rescued']} | {r['new_bridges']} | "
              f"{100*r['mean_dice_change']:+.2f} | {r['screen_pass']}",flush=True)
    print('Existing joins at 0.50:',results[0]['already_bridged'])
    print('Completed | 143 anchor pairs reproduced | no training | no official test images')

if __name__=='__main__':
    main()
