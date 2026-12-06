"""Synthetic-only engineering of a bounded, label-free contrast intervention."""
import numpy as np
from scipy.ndimage import shift,gaussian_filter,distance_transform_edt
from ridge_core import diameter
def maps(rgb,f):
    g=gaussian_filter(rgb[:,:,1].astype(np.float32),.8)
    d=diameter(f); lateral=np.clip(d/240,1.5,5.0); longitudinal=8*lateral
    def move(z,y,x):return shift(z,(y,x),order=1,mode='reflect',prefilter=False)
    signed=[];bridge=[]
    for a in np.arange(8)*np.pi/8:
        t=np.array([np.sin(a),np.cos(a)]);n=np.array([-t[1],t[0]])
        c=.5*(move(g,*(n*lateral))+move(g,*(-n*lateral)))-g
        shoulders=np.minimum(move(c,*(t*longitudinal)),move(c,*(-t*longitudinal)))
        # Weak-but-present ridge bracketed by stronger support in same direction.
        q=np.maximum(0,shoulders-c)*np.minimum(np.maximum(c,0),6)/6
        q[(c<1)|(shoulders<3)]=0
        signed.append(c);bridge.append(q)
    valid=distance_transform_edt(f)>max(8,longitudinal*2)
    return np.maximum(np.max(signed,axis=0),0)*valid,np.max(bridge,axis=0)*valid
def equal_budget(rgb,f,budget_frac=.02,delta=12):
    conventional,paired=maps(rgb,f)
    # Same count and same decrement among eligible pixels, deterministic ties.
    k=min(int(f.sum()*budget_frac),int((paired>0).sum()))
    def apply(a):
        idx=np.flatnonzero(a>0)
        order=np.lexsort((idx,-a.flat[idx])); take=idx[order[:k]]
        z=rgb.copy();channel=z[:,:,1].copy(); masked=np.zeros(f.shape,bool);masked.flat[take]=True
        channel[masked]=np.maximum(channel[masked].astype(np.int16)-delta,0)
        z[:,:,1]=channel
        assert np.array_equal(z[:,:,[0,2]],rgb[:,:,[0,2]]) and np.array_equal(z[~f],rgb[~f])
        assert masked.sum()==k
        return z,masked
    return dict(oriented=apply(conventional),local_bottleneck=apply(paired)),k
if __name__=='__main__':
    yy,xx=np.mgrid[0:192,0:192]
    f=(yy-96)**2+(xx-96)**2<88**2
    weak=(xx>=86)&(xx<=104)
    signal=np.exp(-.5*((yy-81)/1.15)**2)*np.where(weak,5,22)
    distract=12*np.exp(-.5*((yy-116)/1.1)**2)
    g=np.where(f,125-signal-distract,0).astype(np.uint8)
    rgb=np.stack([g,g,g],axis=-1)
    bank,k=equal_budget(rgb,f,.01,12)
    roi=(np.abs(yy-81)<=2)&weak
    scored={m:int((v[1]&roi).sum()) for m,v in bank.items()}
    assert k>0 and scored['local_bottleneck']>scored['oriented'],scored
    print('SYNTHETIC PASS',dict(equal_pixel_budget=k,weak_ridge_counts=scored))
