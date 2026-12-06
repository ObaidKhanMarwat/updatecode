import numpy as np
def positions(length,tile):
    stride=tile*2//3
    assert tile in (96,192,384) and length>0
    return [s for s in range(-2*stride,length,stride) if s+tile>0]
def tiled(rgb,tile,predict,batch):
    h,w=rgb.shape[:2]; ys,xs=positions(h,tile),positions(w,tile)
    t,l=-min(0,ys[0]),-min(0,xs[0])
    b,r=max(0,ys[-1]+tile-h),max(0,xs[-1]+tile-w)
    pad=np.pad(rgb,((t,b),(l,r),(0,0)),mode='reflect')
    coords=[(y+t,x+l) for y in ys for x in xs]
    win=np.maximum(np.hanning(tile),.001).astype(np.float32)
    weight=np.outer(win,win)
    total=np.zeros(pad.shape[:2],np.float32);den=np.zeros_like(total)
    for i in range(0,len(coords),batch):
        g=coords[i:i+batch]
        images=np.stack([pad[y:y+tile,x:x+tile] for y,x in g])
        probs=predict(images)
        assert probs.shape==(len(g),tile,tile) and np.isfinite(probs).all()
        for p,(y,x) in zip(probs,g):
            roi=np.s_[y:y+tile,x:x+tile]
            total[roi]+=p*weight;den[roi]+=weight
    roi=np.s_[t:t+h,l:l+w]
    assert (den[roi]>0).all()
    return total[roi]/den[roi],len(coords)
