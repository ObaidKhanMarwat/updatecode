import math
import numpy as np
from scipy.ndimage import gaussian_filter as gauss, label, binary_fill_holes, distance_transform_edt
SIGMAS=np.geomspace(.8,9.6,10)
def fov_from_image(rgb):
    labs,n=label(rgb.max(2)>16)
    counts=np.bincount(labs.ravel(),minlength=n+1);counts[0]=0
    assert n and counts.max()>100
    f=binary_fill_holes(labs==counts.argmax())
    assert .35<f.mean()<.99
    return f
def diameter(f):return math.sqrt(4*f.sum()/math.pi)
def ridge(rgb,f):
    g=rgb[:,:,1].astype(np.float32)/255.
    val=np.zeros(f.shape,np.float32)
    best=val.copy()
    for s in SIGMAS:
        a=gauss(g,s,order=(2,0))*s*s
        c=gauss(g,s,order=(0,2))*s*s
        b=gauss(g,s,order=(1,1))*s*s
        d=np.sqrt(np.square(a-c)+4*np.square(b))
        hi=(a+c+d)*.5; lo=(a+c-d)*.5
        resp=np.maximum(hi,0)*np.exp(-2*np.square(lo/(np.maximum(hi,0)+1e-6)))
        pick=resp>val
        best[pick]=math.log(s)
        val[pick]=resp[pick]
    inside=distance_transform_edt(f)>max(20,diameter(f)*.035)
    assert inside.any()
    cutoff=float(np.quantile(val[inside],.9))
    assert cutoff>0
    w=(np.clip(val/cutoff,0,3)-.9).clip(0)*inside
    if w.sum()==0:
        raise ValueError('No identifiable image ridges.')
    return best,w
def fit(rgb):
    f=fov_from_image(rgb);z,w=ridge(rgb,f)
    mu=float((z*w).sum()/w.sum())
    v=float((np.square(z-mu)*w).sum()/w.sum())
    return dict(d=diameter(f),mu=mu,var=v)
def view_scales(f,source):
    return np.clip(source['diameter']/diameter(f)*np.array([.8,1.,1.25]),.45,1.35)
def log_weights(mu,sigma,logs):
    v=-.5*np.square((mu+logs)/sigma)
    e=np.exp(v-v.max(axis=0))
    return e/e.sum(axis=0)
def gates(rgb,f,scales,source):
    z,w=ridge(rgb,f)
    logs=np.log(scales)[:,None,None]
    spatial=9*diameter(f)/source['diameter']
    mass=gauss(w,spatial)
    mean=gauss(w*z,spatial)/np.maximum(mass,1e-6)
    mu0=float((w*z).sum()/w.sum())
    glob=log_weights(mu0-source['mu'],source['sd'],logs)
    weights=log_weights(mean-source['mu'],source['sd'],logs)
    reliability=np.clip(mass/.15,0,1)
    choice=weights*reliability+glob*(1-reliability)
    assert np.isfinite(choice).all() and np.max(np.abs(choice.sum(axis=0)-1))<1e-6
    return choice.astype(np.float32),glob.astype(np.float32),mu0
