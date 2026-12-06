import ast,base64,zlib,json,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from factorial import load
from photometry_core import controls
D=Path('contrast_rescue_v1')
# Reconstruct the exact CPU selection without executing model inference.
cpu=(D/'run.py').read_text()
i=cpu.index('OFFSETS=');j=cpu.index('    masks=',i)
snippet=cpu[i:j].replace('regions.append((j,p,q,int((dose>0).sum()),int(dose.sum())))',
'''regions.append((j,p,q,int((dose>0).sum()),int(dose.sum())))
        v=dose>0
        recipes.setdefault(eye,[]).append(dict(index=j,positive=pp[v].tolist(),negative=qq[v].tolist(),
                                darken=dose[v].tolist(),negative_corridor=q.tolist()))''')
from scipy.ndimage import gaussian_filter
with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:data,photo,_=load(z)
banks=json.loads(Path('support_probe/new_equal_geometry_contrast_corridors.json').read_text())['bank']
ref={r['eye']:{p['j']:p for p in r['rows']} for r in json.loads(Path('support_probe/wnet_contrast_matched_results.json').read_text())['per_eye']}
recipes={}
exec(snippet,globals())
prior=json.loads((D/'cpu_result.json').read_text())['per_eye']
for eye in prior:
    assert [(v['positive_index'],v['edit_pixels'],v['dose']) for v in eye['regions']]==[
        (v['index'],len(v['darken']),sum(v['darken'])) for v in recipes[eye['eye']]]
assert sum(map(len,recipes.values()))==76
(D/'edit_recipe.json').write_text(json.dumps(recipes,separators=(',',':')))
s=Path('factorial.py').read_text()
i=s.index('def summarize(');j=s.index('def execute(',i)
s=s[:i]+'''def apply_edits(adj,f,recipe):
    a=adj.copy();b=adj.copy()
    seenp=set();seenn=set()
    for r in recipe:
        p=np.asarray(r['positive'],int);q=np.asarray(r['negative'],int)
        d=np.asarray(r['darken'],int)
        assert p.shape==q.shape==(len(d),2) and np.all((d>0)&(d<=20))
        assert (q-p==q[0]-p[0]).all()
        pi,pj=p.T;qi,qj=q.T
        assert f[pi,pj].all() and f[qi,qj].all()
        assert not (set(map(tuple,p))&seenp or set(map(tuple,q))&seenn)
        seenp.update(map(tuple,p));seenn.update(map(tuple,q))
        d=np.minimum(d,np.minimum(adj[pi,pj].min(1),adj[qi,qj].min(1)))
        a[pi,pj]=(adj[pi,pj].astype(int)-d[:,None]).astype(np.uint8)
        b[qi,qj]=(adj[qi,qj].astype(int)-d[:,None]).astype(np.uint8)
    dp=adj.astype(np.int16)-a;dc=adj.astype(np.int16)-b
    assert dp.min()==dc.min()==0
    assert np.array_equal(np.bincount(dp.ravel()),np.bincount(dc.ravel()))
    return a,b,{'edited_pixels_each':int((dp>0).any(axis=2).sum()),'one_channel_intensity_sum':int(dp[:,:,0].sum())}

def summarize_rescue(rows):
    flat=[r for e in rows for r in e['paths']]
    tags=['clean','positive_edit','negative_edit']
    result={k:dict(positive=sum(r[k][0] for r in flat),negative_total=sum(r[k][1] for r in flat),
        new_negative_joins=sum(r[k][1] and not r['clean'][1] for r in flat)) for k in tags}
    result['analysis']={'extra_recoveries_vs_control':result['positive_edit']['positive']-result['negative_edit']['positive'],
       'eyes_favoring_positive_edit':sum(sum(r['positive_edit'][0] for r in e['paths'])>
             sum(r['negative_edit'][0] for r in e['paths']) for e in rows)}
    return result

'''+s[j:]
s=s.replace('def execute(args,data,photo,source):','''def execute(args,data,photo,source):
    here=Path(__file__).parent
    bank=json.loads((here/'edit_recipe.json').read_text())
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(bank)==12 and sum(map(len,bank.values()))==76''')
i=s.index('            arms={}');j=s.index("\n    with (args.out",i)
s=s[:i]+'''            ap,an,dose=apply_edits(adj,f,bank[eye])
            flags={}
            for k,v in [('clean',adj),('positive_edit',ap),('negative_edit',an)]:
                hit,_=inference(v,1.)
                flags[k]=(hit>.50)&f
            assert [connected(flags['clean'],f,p) for p in paths]==anchors[eye]['native_rgb']
            vals=[]
            for r in bank[eye]:
                j=r['index'];p,q=paths[j],r['negative_corridor']
                assert np.array_equal(np.diff(p,axis=0),np.diff(q,axis=0))
                assert not connected(y,f,q)
                events={k:[connected(v,f,p),connected(v,f,q)] for k,v in flags.items()}
                assert not events['clean'][0]
                vals.append(dict(index=j,**events))
            row=dict(eye=eye,dose=dose,paths=vals,seconds=time.monotonic()-start)
            rows.append(row)
            log.write(json.dumps(row)+'\\n');log.flush()
            print(eye,len(vals),'pairs and baseline anchors matched',flush=True)
    assert sum(len(r['paths']) for r in rows)==76
    payload=dict(scope='RETA development contrast intervention; annotated locations, not automatic repair',training=False,
           official_test_images=0,checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,
           gpu=torch.cuda.get_device_name(0),summary=summarize_rescue(rows),per_eye=rows)
'''+s[j:]
s=s.replace('reta_factorial_results.json','reta_contrast_rescue.json')
compile(s,'contrast_runner.py','exec')
ns={'__name__':'_audit'};exec(s,ns)
for eye,img,f,y,routes in data:
    adj=controls(img,f,photo['rgb_reference'],photo['source_median'])['affine_rgb']
    aa,bb,log=ns['apply_edits'](adj,f,recipes[eye])
    assert log['edited_pixels_each']>0 and aa.shape==bb.shape==(1024,1024,3)
dummy=dict(paths=[{'clean':[False,False],'positive_edit':[True,False],'negative_edit':[False,True]}])
assert ns['summarize_rescue']([dummy])['analysis']['extra_recoveries_vs_control']==1
(D/'contrast_runner.py').write_text(s)
(D/'PROTOCOL.md').write_text('''Reference-assisted intervention on RETA train-split development images. Fixed 76 location pairs from the prior frozen Little W-Net intervention; all positive paths were disconnected in the prior U-PEN+RGB native view. Apply the same integer darkening doses at corresponding real-vessel and geometry/contrast-matched negative locations. Contrast computed on raw images, edits applied after fixed RGB adjustment; symmetric clipping preserves equal-dose histograms. Exact native anchor at .50 verified. Compare clean, positive-only edit, and negative-only edit, scoring positive restored connections and new negative joins vs clean. No threshold sweep or fitting. Not a deployment method or an estimate of natural disease/clinical errors. No official test.
''')
files={n:D/n for n in ('contrast_runner.py','PROTOCOL.md','edit_recipe.json')}
files['anchor_paths.json']=Path('fusion_trial/anchor_paths.json')
# The base bundle already includes PROTOCOL.md; avoid overwriting it.
files['RESCUE_PROTOCOL.md']=files.pop('PROTOCOL.md')
t=Path('matched_probe/UPEN_RETA_Matched_Kaggle_Cell.txt').read_text()
tree=ast.parse(t)
old=ast.literal_eval(next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='PAYLOADS' for v in n.targets)).value)
new={n:(base64.b64encode(zlib.compress(p.read_bytes(),9)).decode(),hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in files.items()}
assert t.count(repr(old))==1
t=t.replace(repr(old),repr(new),1).replace('upen_reta_matched_','upen_reta_contrast_rescue_').replace("str(run/'matched_runner.py')","str(run/'contrast_runner.py')").replace('UPEN_RETA_Matched_Results.zip','UPEN_RETA_Contrast_Rescue_Results.zip').replace('reta_matched_support.json','reta_contrast_rescue.json')
compile(t,'kaggle new cell','exec')
(D/'UPEN_RETA_Contrast_Rescue_Kaggle_Cell.txt').write_text(t)
print('CPU PASS | 76 exact reference pairs | equal dose in 12 eyes | matched anchor runner and cell compile')
