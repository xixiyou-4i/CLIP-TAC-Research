"""Independently evaluate saved assignments against original CIFAR-10 labels."""
import sys, json, csv
sys.dont_write_bytecode=True
from src.core import ROOT,dataset,np
from sklearn.metrics import normalized_mutual_info_score,adjusted_rand_score,confusion_matrix
from scipy.optimize import linear_sum_assignment
from PIL import Image

def verify(out):
    _,_,labels=dataset(10000,42)
    info=json.loads((out/'experiment.json').read_text(encoding='utf8'))
    with (out/'scores.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len(rows) in (2,36)
    records={}
    for row in rows:
        name,seed=row['method'],int(row['seed'])
        idx,y,k,a=np.loadtxt(out/f'{name}_s{seed}.csv',delimiter=',',skiprows=1,dtype=int,unpack=True)
        assert np.array_equal(idx,np.arange(10000)) and np.array_equal(y,labels)
        assert np.array_equal(np.unique(k),np.arange(10))
        assert sorted([int(np.unique(a[k==c]).item()) for c in range(10)])==list(range(10))
        mat=confusion_matrix(y,k)
        i,j=linear_sum_assignment(-mat)
        correct=mat[i,j].sum()
        assert correct==int(row['correct'])==(a==y).sum()
        vals=[correct/len(y),normalized_mutual_info_score(y,k),adjusted_rand_score(y,k)]
        np.testing.assert_allclose(vals,[float(row[v]) for v in ['ACC','NMI','ARI']],atol=1e-10)
        if seed==42 and name in ('baseline','tac'):
            np.testing.assert_array_equal(confusion_matrix(y,a),np.loadtxt(out/f'{name}_confusion.csv',delimiter=','))
            records[name]=a
    assert info['recovered']==int(((records['baseline']!=labels)&(records['tac']==labels)).sum())
    assert info['regressed']==int(((records['baseline']==labels)&(records['tac']!=labels)).sum())
    for name,n in [('train_text',50000),('test_text',10000),('centers',167)]:
        x=np.load(out/f'{name}.npy')
        assert x.shape==(n,512) and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
    with (out/'nouns.csv').open(encoding='utf-8-sig') as f:
        nouns=list(csv.DictReader(f))
    assert len(nouns)==len({r['row_id'] for r in nouns})==info['selected_rows']
    assert np.bincount([int(r['center']) for r in nouns]).max()<=5
    for name in ['comparison.png']+(['sensitivity.png'] if len(rows)>2 else []):
        with Image.open(out/name) as im: im.verify()
    print('PASS',out.name,len(rows),'evaluations, assignments, features, selection limits and plots',flush=True)

if __name__=='__main__':
    path=ROOT/sys.argv[1] if len(sys.argv)>1 else max((ROOT/'results').glob('tac_*/experiment.json'),key=lambda p:p.stat().st_mtime).parent
    verify(path)
