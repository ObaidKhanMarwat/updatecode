"""Differentiable support contrast; scored samples must be verified fit-only."""
import torch
from torch.nn import functional as F

def soft_floor(z,valid,tau=.35):
    if z.ndim!=2 or valid.shape!=z.shape or valid.dtype!=torch.bool:
        raise ValueError('Expected [batch, path] logits and boolean validity')
    if (valid.sum(1)<4).any():
        raise ValueError('Need at least four annotated-background positions per pair')
    z=z.float()
    scaled=(-z/tau).masked_fill(~valid,-torch.inf)
    return -tau*(torch.logsumexp(scaled,dim=1)-valid.sum(1).float().log())

def components(pos,neg,valid):
    return soft_floor(pos,valid),soft_floor(neg,valid)

def hard_pair(pos,neg,valid,mode):
    a,b=components(pos,neg,valid)
    if mode=='paired':
        return (.5*F.softplus((.5-a+b)/.5)).mean()
    if mode=='independent':
        return ((F.softplus(.25-a)+F.softplus(.25+b))*.5).mean()
    raise ValueError(mode)
