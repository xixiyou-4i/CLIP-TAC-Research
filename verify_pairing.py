""" independently check saved assignments and compare two reference labelings """
from pathlib import Path
import csv,numpy as np,statistics as st
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from collections import defaultdict
root=Path(__file__).resolve().parent/'results'/'pairing_check'
def calc(y,k):
    m=np.zeros((10,10),int)
    np.add.at(m,(y,k),1)
    i,j=linear_sum_assignment(-m)
    return m[i,j].sum()/len(k),normalized_mutual_info_score(y,k),adjusted_rand_score(y,k)
groups=defaultdict(list)
with (root/'scores.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
assert len(rows)==15
for row in rows:
    m,sh,s=row['method'],row['permutation'],row['seed']
    data=np.load(root/f'{m}_{sh}_{s}.npz')
    i,k,y,p=[data[kk] for kk in ['index','cluster','truth','perm']]
    assert np.array_equal(i,np.arange(10000)) and np.array_equal(np.sort(p),i)
    if m=='shuffled': assert (p!=i).all()
    metrics=calc(y,k)
    np.testing.assert_allclose(metrics,[float(row[a]) for a in ['ACC','NMI','ARI']],atol=1e-12)
    assert np.sum(data['aligned']==y)==int(row['correct'])
    groups[m].append(metrics)
    if m=='shuffled':groups['donor'].append(calc(y[p],k))
with (root/'verified.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['ref','n','ACC','sd','NMI','ARI','min_ACC','max_ACC'])
    for name,vals in groups.items():
        a,b,c=zip(*vals)
        rec=[name,len(vals),st.mean(a),st.stdev(a),st.mean(b),st.mean(c),min(a),max(a)]
        w.writerow(rec)
        print(rec)
