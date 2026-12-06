"""Image-only preprocessing, identical integer dose across experimental arms."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates,binary_erosion
def hessian(g,s):
    a=gaussian_filter(g,s,order=(2,0))*s*s
    b=gaussian_filter(g,s,order=(1,1))*s*s
    c=gaussian_filter(g,s,order=(0,2))*s*s
    diff=np.hypot(a-c,2*b)
    hi=(a+c+diff)*.5;lo=(a+c-diff)*.5
    r=np.clip(hi-np.abs(lo),0,None)
    normal_theta=.5*np.arctan2(2*b,a-c)
    return r,normal_theta

def views(rgb,f):
    g=rgb[:,:,1].astype(np.float32)
    bg=gaussian_filter(g*f,4)/np.maximum(gaussian_filter(f.astype(np.float32),4),1e-8)
    dark=bg-g
    eroded=binary_erosion(f,iterations=12,border_value=0)
    valid=eroded&(dark>=2)&(dark<=24)&(rgb.min(2)>=8)
    pix=np.flatnonzero(valid)
    k=min(int(f.sum()*.02),len(pix))
    q1,t1=hessian(g,1.5);q2,t2=hessian(g,3.)
    s1,s2=[r/max(np.quantile(r[eroded],.95),1e-6) for r in (q1,q2)]
    y,x=np.unravel_index(pix,f.shape)
    a=t1[y,x]
    tn=np.stack([-np.sin(a),np.cos(a)])
    normals=np.stack([np.cos(a),np.sin(a)])
    indices=np.stack([y,x])
    side1=map_coordinates(g,indices+normals*4.,order=1,mode='nearest')
    side2=map_coordinates(g,indices-normals*4.,order=1,mode='nearest')
    sym=np.clip((np.minimum(side1,side2)-g[y,x])/8,0,1)
    before=map_coordinates(dark,indices-tn*6.,order=1,mode='nearest')
    after=map_coordinates(dark,indices+tn*6.,order=1,mode='nearest')
    continuity=np.clip(np.minimum(before,after)/8,0,1)
    agreement=np.square(np.cos(a-t2[y,x]))
    cross=np.minimum(s1[y,x],s2[y,x])*agreement*sym*continuity
    scores={'green_only':dark[y,x],'ridge_only':np.maximum(s1,s2)[y,x],
            'persistent_line':cross}
    out={'baseline':rgb}
    for tag,value in scores.items():
        assert np.isfinite(value).all()
        ids=pix[np.lexsort((pix,-value))[:k]]
        copy=rgb.copy()
        copy.reshape(-1,3)[ids]-=8
        delta=rgb.astype(np.int16)-copy
        assert set(np.unique(delta)).issubset({0,8}) and np.count_nonzero(delta)==3*k
        out[tag]=copy
    return out,k

def test():
    rgb=np.full((120,120,3),170,np.uint8)
    f=np.ones((120,120),bool)
    rgb[56:58,20:100]=153
    rgb[36:40,28:32]=150
    out,k=views(rgb,f)
    assert k>=10
    m=np.any(out['persistent_line']!=rgb,axis=2)
    assert m[56:58,45:80].sum()>=10
    assert sum(m.ravel())==k
    print('SYNTHETIC PASS | exact changed-pixel budget and equal darkening',flush=True)
