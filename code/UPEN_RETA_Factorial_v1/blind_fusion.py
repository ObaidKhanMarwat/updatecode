"""No reference inputs: same candidate pixels and exact matched budgets."""
import numpy as np
from scipy.ndimage import gaussian_filter

def thin(mask):
    s = np.pad(mask.astype(bool), 1)
    while True:
        changed = False
        for phase in (0, 1):
            a,b,c,d,e,f,g,h = (s[:-2,1:-1], s[:-2,2:], s[1:-1,2:], s[2:,2:],
                               s[2:,1:-1], s[2:,:-2], s[1:-1,:-2], s[:-2,:-2])
            ring = (a,b,c,d,e,f,g,h)
            n = np.add.reduce(ring, dtype=np.uint8)
            turns = np.add.reduce([~u & v for u,v in zip(ring,ring[1:]+ring[:1])],
                                  dtype=np.uint8)
            keep1,keep2 = ((a&c&e, c&e&g) if phase == 0 else (a&c&g, a&e&g))
            core = s[1:-1,1:-1]
            remove = core & (n >= 2) & (n <= 6) & (turns == 1) & ~keep1 & ~keep2
            if remove.any():
                core[remove] = False
                changed = True
        if not changed:
            return s[1:-1,1:-1]

def fuse(rgb,fov,primary,donor):
    assert rgb.shape==(*fov.shape,3) and primary.shape==donor.shape==fov.shape
    assert np.isfinite(primary).all() and np.isfinite(donor).all()
    a=(primary>.5)&fov
    b=(donor>.5)&fov
    sk=thin(b)
    pix=np.flatnonzero(sk&~a)
    g=rgb[:,:,1].astype(np.float32)
    bg=gaussian_filter(g*fov,4)/np.maximum(gaussian_filter(fov.astype(np.float32),4),1e-8)
    contrast=(bg-g).ravel()[pix]
    strength=donor.ravel()[pix]
    masks={'primary':a,'donor':b,'union':a|b,'centerline_all':a|sk}
    order={k:np.lexsort((pix,-v)) for k,v in [('contrast',contrast),('confidence',strength)]}
    for frac in (25,50,75):
        size=len(pix)*frac//100
        for tag,rank in order.items():
            m=a.copy()
            m.ravel()[pix[rank[:size]]]=True
            assert int(m.sum()-a.sum())==size
            masks[f'{tag}{frac}']=m
    return masks

def synthetic():
    # Eight brighter donor pixels are a decoy; contrast should rank the dark
    # vessel pixels ahead of them even when their donor confidence is lower.
    f=np.ones((55,55),bool)
    rgb=np.full((55,55,3),160,np.uint8)
    rgb[15,10:36,:]=60
    a=np.zeros(f.shape,np.float32)
    a[15,10:18]=.8
    a[15,26:36]=.8
    b=a.copy()
    b[15,18:26]=.7
    b[36,18:26]=.95
    out=fuse(rgb,f,a,b)
    assert out['contrast50'][15,18:26].all() and not out['contrast50'][36,18:26].any()
    assert not out['confidence50'][15,18:26].any() and out['confidence50'][36,18:26].all()
    empty=fuse(rgb,f,a,a)
    assert np.array_equal(empty['contrast50'],a>.5)
    print('SYNTHETIC PASS | same budgets | faint gap vs higher confidence decoy | empty donor',flush=True)
