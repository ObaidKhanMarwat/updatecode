"""Frozen metric definitions for development validation only."""
import numpy as np

def counts(prob,labels,fov=None):
    if prob.shape!=labels.shape or (fov is not None and fov.shape!=labels.shape):
        raise ValueError("Metric shape mismatch.")
    pred=prob>.5
    true=labels>0
    if fov is not None:pred,true=pred[fov>0],true[fov>0]
    return int(np.count_nonzero(pred&true)),int(np.count_nonzero(pred&~true)),int(np.count_nonzero(~pred&true))

def scores(triple):
    tp,fp,fn=triple
    if tp+fp+fn==0:return None,None
    return 2*tp/(2*tp+fp+fn),tp/(tp+fp+fn)

def stitch_uniform(probs,positions,shape):
    if len(probs)!=len(positions) or not np.isfinite(probs).all():
        raise ValueError("Missing/nonfinite tile predictions.")
    accum=np.zeros(shape,dtype=np.float64)
    coverage=np.zeros(shape,dtype=np.int32)
    for tile,(y,x) in zip(probs,positions):
        h,w=tile.shape
        if not (0<=y<=shape[0]-h and 0<=x<=shape[1]-w):raise ValueError("Tile exceeds image bounds.")
        accum[y:y+h,x:x+w]+=tile
        coverage[y:y+h,x:x+w]+=1
    if np.any(coverage==0):raise ValueError("Incomplete full-image coverage.")
    return (accum/coverage).astype(np.float32)
