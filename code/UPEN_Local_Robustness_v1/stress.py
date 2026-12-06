import numpy as np
from photometry_core import controls
def perturb(rgb,f,s,sign):
    """Label-aligned synthetic shading and channel compression; not a real camera simulation."""
    x=rgb.astype(np.float32)/255
    yy,xx=np.mgrid[-1:1:complex(rgb.shape[0]),-1:1:complex(rgb.shape[1])]
    field=1-s*(.23+.18*(1+sign*xx)/2+.09*np.square(yy))
    y=np.empty_like(x)
    y[:,:,0]=x[:,:,0]*field
    y[:,:,1]=np.power(x[:,:,1],1+.24*s)*field
    y[:,:,2]=np.maximum(0,x[:,:,2]*field-.17*s*(.75+.25*sign*xx))
    out=(y*255).round().clip(0,255).astype(np.uint8)
    out[~f]=rgb[~f]
    return out
def normalize(rgb,f,ref):
    return controls(rgb,f,ref['rgb_reference'],ref['source_median'])['affine_rgb']
