"""Source-only screen for a frozen-feature adapter, not a test-set evaluation."""
import argparse, json, hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.optimize import minimize
from scipy.special import expit,logit
from source_bank import RAW,BEST,FP,TRAIN,DEV,MAG,load,sha
PROTO=('source_bank.py','ridge_core.py','source_reference.json','footprint.py','DESIGN.md')
def get_bank(z):
    assert z.testzip() is None
    assert set(z.namelist())=={*PROTO,'bank_manifest.json',*(f'eye_{i}.npz' for i in TRAIN+DEV)}
    for name in PROTO:
        assert z.read(name)==Path(__file__).with_name(name).read_bytes(),name
    m=json.loads(z.read('bank_manifest.json'))
    assert m['fit_ids']==list(TRAIN) and m['development_ids']==list(DEV)
    assert (m['raw_sha256'],m['checkpoint_sha256'],m['protocol_fingerprint'],m['magnification'])==(RAW,BEST,FP,MAG)
    assert m['fitting'] is m['model_weights_changed'] is False and m['official_test_images_used']==m['external_images_used']==0
    rows=m['eyes']
    assert tuple(r['id'] for r in rows)==TRAIN+DEV
    out={}
    for r in rows:
        i=r['id'];name=f'eye_{i}.npz'
        assert r['file']==name and r['split']==('fit' if i in TRAIN else 'development')
        data=z.read(name);assert hashlib.sha256(data).hexdigest()==r['sha256']
        with np.load(BytesIO(data),allow_pickle=False) as zz:
            assert zz.files==['probs']; p=zz['probs']
        assert p.shape==(2,2,584,565) and p.dtype==np.float16 and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
        out[i]=p
    return m,out
def features(p,f):
    p=np.asarray(p,dtype=np.float32)
    a,b=logit(np.clip(p,1e-4,1-1e-4))
    d=(b-a)/4
    scale=538.39/np.sqrt(4*f.sum()/np.pi)
    # Predicted, source-relative support width, not physical vessel caliber.
    union=np.any(p>.5,axis=0)&f
    w=np.clip(maximum_filter(distance_transform_edt(union),size=5)*scale/4,0,2).astype(np.float32)
    return a,np.stack([np.ones_like(a),a/4,d,np.abs(d),w,d*w],axis=-1)
def train(x,b,y,active,teacher,mode):
    assert x.ndim==3 and x.shape[:2]==b.shape==y.shape and x.shape[0]==2
    assert len(active)==x.shape[1] and all(np.isfinite(a).all() for a in [x,b,y,teacher])
    xb=x.reshape(-1,x.shape[-1]);bb=b.ravel();yy=y.ravel();n=len(yy)
    xt=x[1][active];bt=b[1][active];yt=teacher[active] if mode=='paired' else y[1][active]
    assert mode=='plain' or len(bt)>10
    def objective(theta):
        q=bb+xb@theta
        v=np.mean(np.logaddexp(0,q)-yy*q)+.002*np.dot(theta,theta)
        g=xb.T@(expit(q)-yy)/n+.004*theta
        if mode!='plain':
            j=bt+xt@theta
            v+=.08*np.mean(np.logaddexp(0,j)-yt*j)
            g+=.08*(xt.T@(expit(j)-yt))/len(j)
        return v,g
    res=minimize(objective,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True,options={'maxiter':80,'ftol':1e-10})
    assert res.success,res.message
    return res.x
def apply(feat,b,theta):
    return expit(b+np.einsum('...j,j->...',feat,theta))
def stats(mask,p,y,f):
    valid=mask[f]; y=y[f]; tp=int(np.count_nonzero(valid&y)); pn=int(valid.sum());yn=int(y.sum())
    a=np.bincount(np.floor(np.asarray(p[f])*(2048-1)).astype(np.int32),minlength=2048)[::-1]
    b=np.bincount(np.floor(np.asarray(p[f])[y]*(2048-1)).astype(np.int32),minlength=2048)[::-1]
    ap=(b*np.cumsum(b)/np.maximum(1,np.cumsum(a))).sum()/max(1,b.sum())
    return dict(dice=2*tp/max(1,pn+yn),precision=tp/max(1,pn),recall=tp/max(1,yn),ap_2048=float(ap),area=pn)
def thinned(m):
    # Same Zhang–Suen implementation as the previous centerline control.
    from freeze_gap_paths import thin
    return thin(m)
def main():
    ap=argparse.ArgumentParser()
    for k in ('bank','raw','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();assert sha(a.raw)==RAW
    with ZipFile(a.bank) as zz: manifest,bank=get_bank(zz)
    with ZipFile(a.raw) as zz: labels={i:load(zz,i)[1:] for i in TRAIN+DEV}
    # Exactly 16 eyes fit, 12,000 uniform in-FOV locations per eye, both
    # camera realizations at the same coordinates. No development fitting.
    xs,bs,ys,acts,ts=[],[],[],[],[]
    for i in TRAIN:
        y,f=labels[i];r=np.random.default_rng(3100+i)
        idx=np.sort(r.choice(np.flatnonzero(f),12000,replace=False))
        fs=[features(p,f) for p in bank[i]]
        xs.append(np.stack([x.reshape(-1,x.shape[-1])[idx] for b,x in fs]))
        bs.append(np.stack([b.flat[idx] for b,x in fs]))
        yy=y.flat[idx];ys.append(yy.astype(np.float64))
        teacher=bank[i][0,0].flat[idx].astype(np.float64)
        stress=bank[i][1,0].flat[idx].astype(np.float64)
        acts.append((np.where(yy,teacher,1-teacher)>=.8)&(np.where(yy,stress,1-stress)<.65))
        ts.append(teacher)
    X=np.asarray(np.concatenate(xs,axis=1),dtype=np.float64,order='C')
    B=np.asarray(np.concatenate(bs,axis=1),dtype=np.float64,order='C')
    Y=np.repeat(np.concatenate(ys)[None],2,axis=0)
    act=np.concatenate(acts);t=np.concatenate(ts)
    assert act.sum()>10 and np.isfinite(X).all()
    heads={
        'plain_stack':train(X[:,:,:3],B,Y,act,t,'plain'),
        'matched_unpaired':train(X,B,Y,act,t,'plain'),
        'matched_hard_target':train(X,B,Y,act,t,'hard'),
        'paired':train(X,B,Y,act,t,'paired'),
    }
    rows=[]
    for i in DEV:
        y,f=labels[i]
        for cam,p0 in enumerate(bank[i]):
            p=p0.astype(np.float32)
            b,x=features(p,f); combined=p.mean(0); maximum=p.max(0)
            baseline=p[0]>.5; donor=thinned((p[1]>.5)&f)&~baseline
            probs=dict(short=p[0],moderate=p[1],mean=combined,union=maximum,
                centerline=np.where(donor, np.maximum(p[0],.5001),p[0]))
            probs.update({m:apply(x[...,:len(h)],b,h) for m,h in heads.items()})
            vals={m:stats(q>.5,q,y,f) for m,q in probs.items()}
            rows.append(dict(eye=i,camera='native' if cam==0 else 'magnified',methods=vals))
    means={}
    for cam in ('native','magnified'):
        means[cam]={m:{k:float(np.mean([r['methods'][m][k] for r in rows if r['camera']==cam]))
                        for k in ('dice','precision','recall','ap_2048')} for m in probs}
    c=max((m for m in probs if m!='paired'),key=lambda m:means['magnified'][m]['dice']); cand=means['magnified']['paired']
    gains={k:cand[k]-means['magnified'][c][k] for k in cand}
    native_control=max(means['native'][m]['dice'] for m in probs if m!='paired')
    native_drop=means['native']['paired']['dice']-native_control
    won=sum(r['methods']['paired']['dice']>r['methods'][c]['dice'] for r in rows if r['camera']=='magnified')
    gate=dict(comparator=c,magnified_delta=gains,native_dice_delta_vs_best=native_drop,magnified_eyes_won=won,
              passed=bool(gains['dice']>=.01 and gains['precision']>=-.01 and gains['ap_2048']>=0 and native_drop>=-.01 and won>=3))
    out=dict(bank_sha256=sha(a.bank),fit_ids=list(TRAIN),development_ids=list(DEV),fixed_threshold=.5,
       sampled_pairs=X.shape[1],focused_pairs=int(act.sum()),backbone_updated=False,head_fit=True,
       official_test_images=0,heads={k:v.tolist() for k,v in heads.items()},per_eye=rows,means=means,gate=gate)
    with a.out.open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(dict(means=means,gate=gate),indent=2))
if __name__=='__main__':main()
