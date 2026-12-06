import ast,base64,zlib,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
D=Path('matched_probe')
s=Path('support_probe/support_runner.py').read_text()
i=s.index('def threshold_table');j=s.index('def execute',i)
s=s[:i]+'''from scipy.ndimage import label
N8=np.ones((3,3),np.uint8)
def pair_path_maps(path,p,q,f):
    pth=np.asarray(path)
    (top,bot),(left,right)=[(max(0,a-3),min(n,b+4)) for a,b,n in zip(pth.min(0),pth.max(0),p.shape)]
    rr,cc=np.ogrid[top:bot,left:right]
    d2=(rr[...,None]-pth[:,0])**2+(cc[...,None]-pth[:,1])**2
    roi=np.s_[top:bot,left:right]
    local=f[roi]&(d2.min(2)<=9)
    one,two=d2[...,0]<=4,d2[...,-1]<=4
    def measure(prob):
        data=prob[roi]
        def test(t):
            lab,_=label((data>t)&local,N8)
            return bool((set(lab[one])&set(lab[two]))-{0})
        old=test(.5)
        lo=0.;hi=1.
        if not test(0.):
            return 0.,old,[False]*len(THRESHOLDS)
        for _ in range(12):
            t=(lo+hi)/2
            if test(t): lo=t
            else: hi=t
        return lo,old,[test(t) for t in THRESHOLDS]
    return {'native':measure(p),'resized':measure(q)}

def summarize(rows):
    report={}
    for arm in ('native','resized','either'):
        def getter(v,k):
            if arm!='either':return v[k][arm]
            a,b=v[k]['native'],v[k]['resized']
            return max(a[0],b[0]),a[1] or b[1],[x or y for x,y in zip(a[2],b[2])]
        pair=[(getter(v,'positive'),getter(v,'negative')) for eye in rows for v in eye['pairs']]
        qualified=[(a,b) for a,b in pair if not(a[1] or b[1])]
        dif=[a[0]-b[0] for a,b in qualified]
        table=[{'threshold':t,'positive_connected':sum(a[2][i] for a,b in qualified),
            'negative_connected':sum(b[2][i] for a,b in qualified)} for i,t in enumerate(THRESHOLDS)]
        report[arm]=dict(pairs=len(pair),negative_already_at_050=sum(b[1] for a,b in pair),
            both_disconnected_at_050=len(dif),positive_higher=sum(x>1/4096 for x in dif),
            negative_higher=sum(x< -1/4096 for x in dif),tied=sum(abs(x)<=1/4096 for x in dif),
            median_support_margin=float(np.median(dif)) if dif else None,table=table)
    return report

def synth():
    f=np.ones((40,40),bool);p=np.zeros(f.shape,np.float32)
    path=[[15,x] for x in range(5,32)]
    p[15,5:32]=.9;p[15,14:19]=.37
    out=pair_path_maps(path,p,p,f)['native']
    assert .3697 < out[0] < .3701 and not out[1] and out[2]==[False,False,False,True,True,True]
    assert pair_path_maps(path,p*0,p*0,f)['native'][0]==0.
    assert pair_path_maps(path,p+.22,p+.22,f)['native'][1]
    row=dict(pairs=[dict(positive=pair_path_maps(path,p,p,f),negative=pair_path_maps(path,p*0,p*0,f))])
    res=summarize([row])
    assert res['either']['positive_higher']==1 and res['either']['table'][3]['positive_connected']==1
    json.dumps(res,allow_nan=False)
    print('SYNTHETIC PASS | matched support, exact cutoffs, JSON',flush=True)

'''+s[j:]
s=s.replace("""    negatives=json.loads((here/'negative_paths.json').read_text())
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(negatives)==12 and sum(map(len,negatives.values()))==288""","""    bank=json.loads((here/'new_equal_geometry_corridors.json').read_text())['bank']
    anchors=json.loads((here/'anchor_paths.json').read_text())
    assert len(bank)==12 and sum(map(len,bank.values()))==398""")
i=s.index('            bad=negatives[eye]');j=s.index("\n    with (args.out",i)
s=s[:i]+'''            n,_=inference(adj,1.)
            b,_=inference(adj,scale)
            for key,arr in [('native_rgb',n),('resized_rgb',b)]:
                assert [connected((arr>.5)&f,f,path) for path in paths]==anchors[eye][key]
            pairs=[]
            for v in bank[eye]:
                idx=v['positive_index']
                a,q=paths[idx],v['negative_corridor']
                assert np.array_equal(np.diff(a,axis=0),np.diff(q,axis=0))
                assert not connected(y,f,q)
                pos=pair_path_maps(a,n,b,f)
                neg=pair_path_maps(q,n,b,f)
                assert not(pos['native'][1] or pos['resized'][1])
                pairs.append({'positive_index':idx,'positive':pos,'negative':neg})
            row={'eye':eye,'pairs':pairs,'seconds':time.monotonic()-start}
            rows.append(row)
            log.write(json.dumps(row)+'\\n');log.flush()
            print(eye,len(pairs),'geometry pairs | anchors match',flush=True)
    results=summarize(rows)
    assert all(v['pairs']==398 for v in results.values())
    payload=dict(scope='RETA development geometry-matched reference audit; no method or threshold selected',training=False,official_test_images=0,
        checkpoint_sha256=SHA,protocol_fingerprint=FINGERPRINT,epoch=19,gpu=torch.cuda.get_device_name(0),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,thresholds=list(THRESHOLDS),summary=results,per_eye=rows)
'''+s[j:]
s=s.replace('reta_support_results.json','reta_matched_support.json')
compile(s,'matched_runner.py','exec')
ns={'__name__':'_mock'};exec(s,ns);ns['synth']()
(D/'matched_runner.py').write_text(s)
(D/'PROBE_PROTOCOL.md').write_text('''Exploratory test with frozen U-PEN on the 12 RETA public train-split development eyes.
Study population is 398 positive paths missed by both frozen views at 0.50, each paired with a translated, shape-identical, reference-negative corridor in the same eye. Control generation is separate and fixed. Reference is used for the benchmark only, not model inference.
Record the highest cutoff permitting a connection in each local region, bracketed to 1/4096, and exact decisions at the same six cutoffs. Each view reported separately and either uses the maximum or the decision OR, never mask union. The conditional comparison excludes pairs already connected in a negative at 0.50 and reports how many were excluded. Ties within 1/4096 are retained. Paired evidence differences are exploratory and not clinical false-positive rates. No fitting/test split or method claim.
''')
paths={n:D/n for n in ('matched_runner.py','PROBE_PROTOCOL.md')}
paths.update({'new_equal_geometry_corridors.json':Path('support_probe/new_equal_geometry_corridors.json'),'anchor_paths.json':Path('fusion_trial/anchor_paths.json')})
p=Path('support_probe/UPEN_RETA_Support_Kaggle_Cell.txt').read_text()
tree=ast.parse(p)
old=ast.literal_eval(next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAYLOADS' for t in n.targets)).value)
new={n:(base64.b64encode(zlib.compress(f.read_bytes(),9)).decode(),hashlib.sha256(f.read_bytes()).hexdigest()) for n,f in paths.items()}
assert p.count(repr(old))==1
p=p.replace(repr(old),repr(new),1).replace('upen_reta_support_','upen_reta_matched_')
p=p.replace("str(run/'support_runner.py')","str(run/'matched_runner.py')").replace('UPEN_RETA_Support_Results.zip','UPEN_RETA_Matched_Results.zip').replace('reta_support_results.json','reta_matched_support.json')
compile(p,'new cell','exec')
(D/'UPEN_RETA_Matched_Kaggle_Cell.txt').write_text(p)
print('READY | matched runner, synthetic cases, counters, and launcher verified')
