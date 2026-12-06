"""Label-blind coverage diagnostic: do not select routes using reference labels."""
import numpy as np
from scipy.ndimage import binary_dilation,find_objects,label
from blind_fusion import thin
N8=np.ones((3,3),bool)
def proposals(p,f):
    a=(p>.5)&f
    soft=(p>.2)&f
    novel=thin(soft)&~a
    t,n=label(novel,N8)
    near=binary_dilation(a,N8)
    count=np.bincount(t.ravel(),minlength=n+1)
    result=a.copy(); kept=0
    for k,sl in enumerate(find_objects(t),1):
        if not 3<=count[k]<=96: continue
        frag=t[sl]==k
        hit=frag&near[sl]
        lab,nc=label(hit,N8)
        if nc<2: continue
        coord=np.argwhere(hit)
        # Require two separated contacts in a bounded component rather than
        # treating a fork immediately beside one existing vessel as a repair.
        ids=lab[hit]
        dist=(coord[:,None,:]-coord[None,:,:])**2
        if not ((dist.sum(2)>=25)&(ids[:,None]!=ids[None,:])).any():continue
        result[sl]|=frag
        kept+=1
    return {'baseline':a,'global_020':soft,'all_soft_centerlines':a|novel,'anchored_routes':result},kept
def test():
    p=np.zeros((60,60),np.float32);f=np.ones(p.shape,bool)
    p[16,4:40]=.3;p[16,4:15]=p[16,28:40]=.8
    p[37,4:32]=.3;p[37,4:15]=.8
    x,k=proposals(p,f)
    assert k==1 and x['anchored_routes'][16,4:40].all()
    assert not x['anchored_routes'][37,15:32].any()
    print('SYNTHETIC PASS | bounded two-contact route kept; unanchored branch rejected',flush=True)
