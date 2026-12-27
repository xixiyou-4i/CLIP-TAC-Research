"""Small correctness checks with no CLIP inference."""
import sys
sys.dont_write_bytecode=True
import numpy as np
from src.tac import spherical_centers,select_nouns,retrieve,fuse,score
from scipy.special import softmax
from scipy.spatial.distance import pdist

rng=np.random.default_rng(42)
def unit(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
x=unit(rng.normal(size=(240,32)).astype('float32'))
t=unit(rng.normal(size=(321,32)).astype('float32'))
centers,labels,history=spherical_centers(x,k=8)
assert len(set(labels))==8
a,g,s=select_nouns(centers,t,top=5,block=17)
ref=softmax(centers@t.T,axis=0)
assert np.array_equal(ref[:,a].argmax(0),g)
np.testing.assert_allclose(ref[:,a].max(0),s,rtol=1e-5)
for k in range(8):
    eligible=np.flatnonzero(ref.argmax(0)==k)
    assert set(a[g==k])==set(eligible[np.argsort(-ref[k,eligible])[:5]])
u=retrieve(x,t[a],block=17)
np.testing.assert_allclose(u,unit(softmax(x@t[a].T/0.005,axis=1)@t[a]),atol=2e-5)
for w in [0,0.2,0.5,0.8,1]:
    np.testing.assert_allclose(pdist(fuse(x,u,w))**2,(1-w)*pdist(x)**2+w*pdist(u)**2,atol=2e-6)
y=np.tile(np.arange(10),100)
metrics,aligned,_=score(y,(y+6)%10)
assert (aligned==y).all() and metrics['ACC']==1
print('PASS spherical fit, word assignment and top-5, batched retrieval, fusion weights, label mapping')
