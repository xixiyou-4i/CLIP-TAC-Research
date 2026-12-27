"""Compare loss and gradients against explicit per-row positive and negative logits."""
import sys
sys.dont_write_bytecode=True
import torch
from src.heads import Objective,Heads
from torch.nn import functional as F
torch.manual_seed(42)
torch.set_num_threads(2)
net=Heads()
assert sum(p.numel() for p in net.parameters())==537620
obj=Objective()
for batch in [64,512]:
    inp=[torch.randn(batch,10,dtype=torch.double,requires_grad=True) for _ in range(4)]
    p,q,r,s=[v.softmax(1) for v in inp]
    def ref(a,b):
        u=F.normalize(torch.cat([a.T,b.T]),dim=1)
        sim=u@u.T/.5
        rows=[]
        for i in range(20):
            pos=(i+10)%20
            rows.append(sim[i,[pos]+[j for j in range(20) if j!=i and j!=pos]])
        return F.cross_entropy(torch.stack(rows),torch.zeros(20,dtype=torch.long))
    ent=lambda a: -(a.mean(0).clamp_min(1e-9)*a.mean(0).clamp_min(1e-9).log()).sum()
    sim=torch.bmm(p.view(batch,1,10),q.view(batch,10,1)).view(-1)
    expected=ref(q,r)+ref(p,s)+F.binary_cross_entropy(sim,torch.ones_like(sim))-5*(ent(p)+ent(q))
    value=obj(p,q,r,s)[0]
    torch.testing.assert_close(value,expected)
    for g,h in zip(torch.autograd.grad(value,inp,retain_graph=True),torch.autograd.grad(expected,inp)):
        torch.testing.assert_close(g,h,rtol=1e-8,atol=1e-10)
    print('PASS batch',batch,'loss and all four gradients')
