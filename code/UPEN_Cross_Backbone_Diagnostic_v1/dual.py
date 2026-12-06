import numpy as np
from scipy.ndimage import label,binary_dilation,find_objects,map_coordinates
from freeze_gap_paths import thin
S=np.ones((3,3),bool)
def apply(a,c,b,f):
    p=(a>.5)&f; cc=(c>.5)&f; w=(b>.5)&f
    u=p|thin(cc)
    low=(b>.15)&f
    labels,n=label(low,S)
    good=np.unique(labels[w]);good=good[good>0]
    wdonor=thin(np.isin(labels,good)&low)&~w
    wstand=w|wdonor
    candidate=thin(wstand)&~u
    comp,n=label(candidate,S)
    primary,_=label(u,S)
    absolute=np.zeros_like(u);selected=np.zeros_like(u)
    for j,roi in enumerate(find_objects(comp),1):
        big=tuple(slice(max(0,s.start-2),min(k,s.stop+2)) for s,k in zip(roi,u.shape))
        part=comp[big]==j
        nn=int(part.sum())
        if nn<3 or nn>80:continue
        contacts=np.unique(primary[big][binary_dilation(part,S)])
        contacts=contacts[contacts>0]
        if not 1<=len(contacts)<=2:continue
        pos=np.argwhere(part)+np.array([s.start for s in big])
        centered=pos-pos.mean(0)
        eig,ve=np.linalg.eigh(centered.T@centered/nn)
        if eig[1]<2*max(.5,eig[0]):continue
        normal=ve[:,0]
        raw=b[tuple(pos.T)]
        floor=float(np.quantile(raw,.2))
        if floor<.20:continue
        absolute[big]|=part
        # Relative against the strongest parallel offset; this is an
        # interference veto, not a claim that the other ridge is nonvessel.
        rivals=[float(np.quantile(map_coordinates(b,(pos+normal*off).T,
                            order=1,mode='nearest'),.2)) for off in (-6,-4,4,6)]
        if floor-max(rivals)>=.08:selected[big]|=part
    def matched(score,k):
        idx=np.flatnonzero(candidate)
        o=np.lexsort((idx,-score.flat[idx]))
        m=u.copy();m.flat[idx[o[:k]]]=True
        return m
    k=int(selected.sum());assert (selected&~candidate).sum()==0
    return dict(affine_rgb=p,upen_centerline=u,lwnet_050=w,lwnet_default=(b>.4196)&f,
          lwnet_centerline=w|thin(low),prob_mean=((a+b)*.5>.5)&f,mask_union=u|w|thin(low),
          dual_centerlines=u|candidate,absolute_geometric=u|absolute,
          rank_w_same_budget=matched(b,k),rank_u_same_budget=matched(a,k),relative_veto=u|selected),k
