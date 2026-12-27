"""Two cluster heads and TAC losses, following Li et al., ICML 2024."""
import torch
from torch import nn
from torch.nn import functional as F

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        def branch():
            return nn.Sequential(nn.Linear(512,512), nn.BatchNorm1d(512), nn.ReLU(),
                                 nn.Linear(512,10), nn.Softmax(dim=1))
        self.text=branch()
        self.image=branch()
        for b in (self.text,self.image):
            for i in (0,3):
                nn.init.trunc_normal_(b[i].weight,std=0.02)

    def forward(self,txt,img):
        return self.text(txt),self.image(img)

def entropy(p):
    marginal=p.mean(0).clamp_min(1e-9)
    return -(marginal*marginal.log()).sum()

class Objective(nn.Module):
    def __init__(self,tau=0.5,alpha=5.):
        super().__init__()
        self.tau=tau
        self.alpha=alpha
        self.register_buffer('diagonal',torch.eye(20,dtype=torch.bool))
        self.register_buffer('positive',(torch.arange(20)+10)%20)

    def distill(self,a,b):
        # Each row represents a class profile across a batch. Exclude self,
        # with one positive and 18 other classes from the two branches.
        u=F.normalize(torch.cat((a.T,b.T)),dim=1)
        sim=(u@u.T)/self.tau
        return F.cross_entropy(sim.masked_fill(self.diagonal,-torch.inf),self.positive)

    def forward(self,t,x,tn,xn):
        dist=self.distill(x,tn)+self.distill(t,xn)
        agreement=(t*x).sum(1)
        consistent=F.binary_cross_entropy(agreement,torch.ones_like(agreement))
        ent=entropy(t)+entropy(x)
        return dist+consistent-self.alpha*ent,dist,consistent,ent
