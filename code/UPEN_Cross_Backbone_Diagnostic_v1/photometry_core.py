import numpy as np
from scipy.ndimage import distance_transform_edt
from ridge_core import diameter
def stats(rgb,f):
    inner=distance_transform_edt(f)>.06*diameter(f)
    q=np.quantile(rgb[inner],[.1,.5,.9],axis=0)
    return q
def controls(rgb,f,ref,const):
    x=rgb.astype(np.float32); q=stats(rgb,f); target=np.asarray(ref)
    gain=np.clip((target[2]-target[0])/np.maximum(q[2]-q[0],4),.5,2.5)
    mapped=((x-q[1])*gain+target[1]).round().clip(0,255).astype(np.uint8)
    mapped[~f]=rgb[~f]
    plain=rgb.copy();plain[:,:,2]=mapped[:,:,2]
    alpha=np.clip((.08-x[:,:,2]/255)/.03,0,1)*f
    fill=rgb.copy();fill[:,:,2]=(x[:,:,2]*(1-alpha)+const*255*alpha).round().clip(0,255).astype(np.uint8)
    return dict(affine_rgb=mapped,affine_blue=plain,median_blue=fill)
