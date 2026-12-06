"""No labels are accepted by the candidate selection functions."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates,label,find_objects
from blind_fusion import thin
N8=np.ones((3,3),bool)
def rank_masks(rgb,p,f):
    a=(p>.50)&f
    new=thin((p>.20)&f)&~a
    g=rgb[:,:,1].astype(float)
    contrast=gaussian_filter(g*f,4)/np.maximum(gaussian_filter(f.astype(float),4),1e-8)-g
    labs,n=label(new,N8)
    chunks=[]
    for k,sl in enumerate(find_objects(labs),1):
        r,c=np.nonzero(labs[sl]==k)
        r=r+sl[0].start;c=c+sl[1].start
        v=p[r,c]
        strength=float(np.quantile(v,.25));color=float(np.quantile(contrast[r,c],.25))
        pts=np.column_stack((r,c))
        ctr=pts-pts.mean(0)
        cov=ctr.T@ctr
        eig,rot=np.linalg.eigh(cov)
        if len(r)>=3 and eig[-1]>1:
            normal=rot[:,0]
            rivals=[]
            for distance in (-7.,-4.,4.,7.):
                q=pts+distance*normal
                z=map_coordinates(p,q.T,order=1,mode='constant',cval=0.)
                inside=map_coordinates(f.astype(np.uint8),q.T,order=0,mode='constant',cval=0)
                if inside.mean()>=.9:rivals.append(float(np.quantile(z[inside>0],.25)))
            comp=max(rivals,default=0.)
        else:
            comp=0.
        chunks.append((np.ravel_multi_index((r,c),p.shape),strength,color,strength-comp))
    budget=int(.90*int(new.sum()))
    result={'baseline':a,'all_soft_centerlines':a|new}
    for name,c in [('confidence',1),('green_contrast',2),('strand_margin',3)]:
        out=a.copy();left=budget
        for group in sorted(chunks,key=lambda o:(-o[c],int(o[0][0]))):
            if not left:break
            idx=group[0];idx=idx[:left];out.ravel()[idx]=True;left-=len(idx)
        assert left==0 and int((out&~a).sum())==budget
        result[name]=out
    return result,budget,len(chunks)
def test():
    p=np.zeros((72,72),np.float32);f=np.ones(p.shape,bool)
    rgb=np.full((*p.shape,3),125,np.uint8)
    # Strongest standalone candidate competes with a parallel line.
    p[12,10:34]=.48;p[16,10:34]=.47
    p[42,10:34]=.36
    p[:,8:10]=.52
    x,k,n=rank_masks(rgb,p,f)
    assert k>0 and n==3
    assert np.all(x['strand_margin'][42,10:34])
    print('SYNTHETIC PASS | exact budget | prefers isolated support to ambiguous parallel lines',flush=True)
