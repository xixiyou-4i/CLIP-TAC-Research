"""Re-score a saved run from row-level predictions and verify class counts."""
import sys
sys.dont_write_bytecode=True
from src.core import ROOT,dataset,np,json
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
import csv
from PIL import Image

def check(run):
    info=json.loads((run/'metrics.json').read_text(encoding='utf8'))
    ids,_,true=dataset(info['n'],info['seed'])
    with (run/'predictions.csv').open(encoding='utf-8-sig') as f:
        r=csv.reader(f)
        next(r)
        ix,y,k,a=np.array(list(r),dtype=int).T
    assert np.array_equal(ids,ix) and np.array_equal(y,true)
    assert len(set(ix))==info['n'] and len(set(k))==10
    cm=np.zeros((10,10),int)
    np.add.at(cm,(k,y),1)
    i,j=linear_sum_assignment(cm,maximize=True)
    assert info['correct']==int(cm[i,j].sum())==int((a==true).sum())
    assert np.isclose(info['ACC'],info['correct']/info['n'])
    assert np.isclose(info['NMI'],normalized_mutual_info_score(y,k))
    assert np.isclose(info['ARI'],adjusted_rand_score(y,k))
    aligned=np.loadtxt(run/'confusion.csv',delimiter=',',skiprows=1)
    assert aligned.sum()==len(ids) and aligned.trace()==info['correct']
    for name in ('baseline.png','samples.png'):
        with Image.open(run/name) as im: im.verify()
    print('PASS',run.name,'correct',info['correct'],'of',len(ix),'classes',np.bincount(y))
    return np.array([ix,y,k,a])

if __name__=='__main__':
    paths=[ROOT/p for p in sys.argv[1:]] or [max((ROOT/'results').glob('*/metrics.json'), key=lambda p:p.stat().st_mtime).parent]
    results=[check(p) for p in paths]
    if len(results)==2:
        assert np.array_equal(*results)
        print('Predictions reproduced exactly.')
