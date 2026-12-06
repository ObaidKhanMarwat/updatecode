"""Source-only color proxy for a research segmentation model; not image restoration."""
import numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt
from ridge_core import diameter
def fields(rgb,f):
    x=rgb.astype(np.float32)/255
    d=diameter(f);inner=distance_transform_edt(f)>d*.06
    def blur(z):
        mask=f.astype(np.float32)
        return gaussian_filter(z*mask,d/96)/np.maximum(gaussian_filter(mask,d/96),1e-4)
    r,g=blur(x[:,:,0]),blur(x[:,:,1])
    phi=np.stack([np.ones_like(r),r,g,r*g,r*r,g*g],axis=-1)
    return x,phi,inner
def fit(xs,ys):
    x=np.concatenate(xs); y=np.concatenate(ys)
    reg=np.diag([1e-9,1e-4,1e-4,1e-4,1e-4,1e-4])
    return np.linalg.solve(x.T@x/len(y)+reg, x.T@y/len(y))
def proxy(rgb,f,h):
    x,phi,inner=fields(rgb,f)
    projected=np.clip(np.einsum('...j,j->...',phi,h),0,1)
    low=x[:,:,2]
    # Repair only near-floor blue pixels; green and red remain identical.
    alpha=np.clip((.08-low)/.03,0,1) * f
    rebuilt=rgb.copy()
    rebuilt[:,:,2]=((low*(1-alpha)+projected*alpha)*255).round().clip(0,255).astype(np.uint8)
    assert np.array_equal(rebuilt[:,:,:2],rgb[:,:,:2]) and np.array_equal(rebuilt[~f],rgb[~f])
    return rebuilt
