"""CPU TAC no-training path adapted from Li et al., ICML 2024."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

@torch.inference_mode()
def spherical_centers(x,k=167,seed=42,iterations=100,restarts=2):
    """Spherical Lloyd iterations. Select by total cosine similarity without true labels."""
    x=torch.as_tensor(x,dtype=torch.float32)
    x=F.normalize(x)
    generator=torch.Generator().manual_seed(seed)
    best=None
    stats=[]
    for r in range(restarts):
        centers=x[torch.randperm(len(x),generator=generator)[:k]]
        before=None
        for i in range(iterations):
            sims=x@centers.T
            scores,assign=sims.max(1)
            if before is not None and torch.equal(before,assign):
                break
            sums=torch.zeros_like(centers)
            sums.index_add_(0,assign,x)
            empty=sums.norm(dim=1)<1e-9
            if empty.any():
                sums[empty]=x[scores.argsort()[:int(empty.sum())]]
            centers=F.normalize(sums)
            before=assign
        scores,assign=(x@centers.T).max(1)
        score=float(scores.mean())
        stats.append({'restart':r,'iterations':i+1,'mean_cosine':score})
        if best is None or score>best[0]:
            best=(score,centers.numpy(),assign.numpy())
    return best[1],best[2],stats

@torch.inference_mode()
def select_nouns(centers,text,top=5,block=8192):
    """Assign each candidate to its most likely center, then take top words by confidence."""
    centers=torch.as_tensor(centers)
    text=torch.as_tensor(text)
    groups=[]
    prob=[]
    for x in text.split(block):
        strength,idx=torch.softmax(x@centers.T,dim=1).max(1)
        groups.append(idx.numpy())
        prob.append(strength.numpy())
    groups=np.concatenate(groups)
    prob=np.concatenate(prob)
    keep=[]
    for k in range(len(centers)):
        members=np.flatnonzero(groups==k)
        keep.extend(members[np.argsort(-prob[members],kind='stable')[:top]])
    keep=np.sort(np.array(keep,dtype=np.int64))
    return keep,groups[keep],prob[keep]

@torch.inference_mode()
def retrieve(image,text,tau=0.005,block=1024):
    if tau<=0 or len(text)==0:
        raise ValueError('Need a positive temperature and non-empty filtered vocabulary')
    text=torch.as_tensor(text)
    output=[]
    for x in torch.as_tensor(image).split(block):
        weights=torch.softmax((x@text.T)/tau,dim=1)
        output.append(F.normalize(weights@text).numpy())
    return np.concatenate(output)

def fuse(x,t,weight):
    if weight==0: return x
    if weight==1: return t
    if not 0<weight<1: raise ValueError('Weight outside [0,1]')
    return np.concatenate([np.float32(np.sqrt(1-weight))*x,np.float32(np.sqrt(weight))*t],axis=1)

def predict(x,seed,threads=4):
    with threadpool_limits(limits=threads):
        km=KMeans(n_clusters=10,n_init=10,random_state=seed,algorithm='lloyd')
        return km.fit_predict(x)

def score(y,pred):
    cm=np.zeros((10,10),np.int64)
    np.add.at(cm,(pred,y),1)
    clusters,classes=linear_sum_assignment(cm,maximize=True)
    mapping=np.empty(len(clusters),dtype=int)
    mapping[clusters]=classes
    aligned=mapping[pred]
    counts=np.zeros_like(cm)
    np.add.at(counts,(y,aligned),1)
    correct=int(np.sum(aligned==y))
    return dict(correct=correct,ACC=correct/len(y),NMI=float(normalized_mutual_info_score(y,pred)),
                ARI=float(adjusted_rand_score(y,pred))),aligned,counts
