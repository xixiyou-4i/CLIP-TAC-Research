"""Recompute scores from the returned predictions on CPU."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from pathlib import Path
import csv,json,sys
METHODS=['image','single','seven','trained']
METRICS=['ACC','NMI','ARI']
def score(y,p,k):
    assert y.shape==p.shape and p.dtype.kind in 'iu' and 0<=p.min()<=p.max()<k
    mat=np.zeros((k,k),np.int64)
    np.add.at(mat,(p,y),1)
    r,c=linear_sum_assignment(mat,maximize=True)
    n=int(mat[r,c].sum())
    return dict(correct=n,clusters=len(np.unique(p)),ACC=n/len(y),
        NMI=float(normalized_mutual_info_score(y,p)),ARI=float(adjusted_rand_score(y,p)))
def verify(out,create=False,fixture=False):
    meta=json.loads((out/'config.json').read_text(encoding='utf8'))
    k,seeds=meta['k'],meta['seeds']
    if not fixture:
        assert k==200 and seeds==[42,123,2026] and meta['mode']=='formal'
        assert meta['train']==100000 and meta['val']==10000 and meta['cuda']
    raw=[];summary=[]
    with np.load(out/'predictions.npz',allow_pickle=False) as a:
        y=a['truth']
        assert len(y)==meta['val'] and np.all(np.bincount(y,minlength=k)==len(y)//k)
        assert len(a.files)==1+4*len(seeds)
        for m in METHODS:
            group=[dict(method=m,seed=s,**score(y,a[f'{m}_{s}'],k)) for s in seeds]
            raw+=group
            row=dict(method=m)
            for metric in METRICS:
                v=[r[metric] for r in group]
                row[metric+'_mean']=np.mean(v)
                row[metric+'_sd']=np.std(v,ddof=1)
            summary.append(row)
    if fixture:return
    for file,rows in [('scores.csv',raw),('summary.csv',summary)]:
        if create:
            with (out/file).open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader();w.writerows(rows)
        with (out/file).open(encoding='utf8') as f:
            data=list(csv.DictReader(f))
        assert len(data)==len(rows)
        for r,d in zip(rows,data):
            assert r['method']==d['method']
            for key in r.keys()-{'method'}:assert abs(float(d[key])-r[key])<1e-9
    for r in summary:print(r['method'],' '.join(f"{m} {r[m+'_mean']*100:.2f} +/- {r[m+'_sd']*100:.2f}" for m in METRICS))
    print('Verified 12 runs, units above in percent.')
if __name__=='__main__':verify(Path(sys.argv[1]))
