"""Development-only, reference-assisted diagnostic; not a deployable method.
Among native+RGB misses, predict success of resized+RGB from known path geometry
and local green contrast. Fit each fold on other eyes only; no threshold tuning.
Basic scores compare predicted thinner/thicker, contrast, and eye-level scaling.
"""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from factorial import load

def auroc(y,s):
    n=int(y.sum());nn=len(y)-n
    return None if n*nn==0 else float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*nn))

def model(train,test,x,y):
    mean=x[train].mean(0);std=np.maximum(x[train].std(0),1e-8)
    xx=np.column_stack([np.ones(len(x)),(x-mean)/std])
    xtr=xx[train];t=y[train].astype(float)
    def fg(w):
        v=xtr@w
        loss=(np.logaddexp(0,v)-t*v).mean()+.05*np.sum(w[1:]**2)
        g=xtr.T@(expit(v)-t)/len(t)+.1*np.r_[0,w[1:]]
        return loss,g
    opt=minimize(fg,np.zeros(xx.shape[1]),jac=True,method='BFGS')
    assert opt.success or np.linalg.norm(opt.jac)<1e-4
    return xx[test]@opt.x

def main(archive):
    with ZipFile(archive) as z:
        assert z.testzip() is None
        rows=json.loads(z.read('reta_factorial_results.json'))['per_eye']
    with ZipFile('UPEN_RETA_Development_Factorial.bin') as z:
        data,photo,src=load(z)
    cases=[];head=[]
    for (i,rgb,f,truth,paths),r in zip(data,rows):
        assert i==r['eye'] and len(paths)==r['n']
        u,v=[np.array(r['arms'][k]['decisions'],dtype=bool) for k in ('native_rgb','resized_rgb')]
        head.append([int(u.sum()),int(v.sum()),int((u|v).sum()),len(paths)])
        width=2*distance_transform_edt(truth&f)
        edge=distance_transform_edt(f)
        g=rgb[:,:,1].astype(float)
        # Fixed local background estimate using only retinal pixels.
        bg=gaussian_filter(g*f,4)/np.maximum(gaussian_filter(f.astype(float),4),1e-8)
        contrast=bg-g
        for j,route in enumerate(paths):
            if u[j]: continue
            p=np.asarray(route);rr,cc=p.T
            arc=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
            features=[np.median(width[rr,cc]), np.median(contrast[rr,cc]), arc,
                np.linalg.norm(p[0]-p[-1])/max(arc,1),np.median(edge[rr,cc]),r['scale']]
            cases.append((i,j,bool(v[j]),[float(a) for a in features]))
    y=np.array([c[2] for c in cases]);eyes=np.array([c[0] for c in cases]);x=np.array([c[3] for c in cases])
    assert (len(y),sum(y))==(458,60)
    preds=np.empty(len(y));by={}
    for eye in sorted(set(eyes)):
        te=eyes==eye
        preds[te]=model(~te,te,x,y)
        by[eye]={'n_misses':int(te.sum()),'resized_recoveries':int(y[te].sum()),
            'combined_auc':auroc(y[te],preds[te]),'thin_auc':auroc(y[te],-x[te,0]),
            'dark_contrast_auc':auroc(y[te],x[te,1])}
    keys=['combined_auc','thin_auc','dark_contrast_auc']
    mean={k:float(np.mean([r[k] for r in by.values() if r[k] is not None])) for k in keys}
    h=np.asarray(head)
    out=dict(archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        scope='Exploratory RETA development only; annotation-assisted; no masks fused; no GPU or test data',
        native=int(h[:,0].sum()),resized=int(h[:,1].sum()),
        best_view_oracle_by_eye=int(h[:,:2].max(axis=1).sum()),either_view_paths=int(h[:,2].sum()),
        total=int(h[:,3].sum()),conditional_misses=len(cases),resized_recoveries=int(y.sum()),
        equal_eye_auc=mean,per_eye=by, cases=cases)
    with open('donor_cue_audit.json','x') as dest:json.dump(out,dest,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
if __name__=='__main__':main(sys.argv[1])
