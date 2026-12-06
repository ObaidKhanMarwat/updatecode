"""Analytic-condition spot check, no trained weights or real images loaded."""
import torch
p=torch.tensor([.55,.77,.91],dtype=torch.float64,requires_grad=True)
r=torch.tensor([.75,.82,.96],dtype=torch.float64)
absolute=(.2*(1-p)).sum()
matched=(.1*(1-p)+.1*(r.detach()-p).relu()).sum()
a=torch.autograd.grad(absolute,p,retain_graph=True)[0]
b=torch.autograd.grad(matched,p,retain_graph=True)[0]
assert torch.equal(a,b)
control=torch.tensor([.45,.82,.96],dtype=torch.float64)
b2=torch.autograd.grad((.1*(1-p)+.1*(control.detach()-p).relu()).sum(),p)[0]
assert b2[0]==-.1 and torch.equal(b2[1:],a[1:])
print('Active hinge, absolute and relative objective gradients:',a.tolist(),b.tolist())
print('Relative objective after one inactive hinge:',b2.tolist())
print('This is an analytic check, not proof about every training batch or bit-identical weights.')
