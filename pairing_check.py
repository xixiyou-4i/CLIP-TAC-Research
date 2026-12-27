"""Hold the 1024-d input and Lloyd parameters fixed, vary text pairing only."""
import csv, json, sys, time
from datetime import datetime
from src.core import ROOT, setup, np, dataset
from src.tac import fuse,predict,score
from train_heads import graph,train_one,torch
setup(42,2,'cpu')
torch.use_deterministic_algorithms(True)
from check_heads import latest
main=latest()
base=ROOT/json.loads((main/'settings.json').read_text(encoding='utf8'))['source']
out=ROOT/'results'/'pairing_check'
out.mkdir(exist_ok=True)
logpath=out/'rerun.log'
def log(s):
    line=f'{datetime.now().isoformat(timespec="seconds")} {s}'
    print(line,flush=True)
    with logpath.open('a',encoding='utf8') as f: print(line,file=f)
if 'train' in sys.argv:
    from tempfile import TemporaryDirectory
    data,meta=graph(base)
    log(f"train: {tuple(data['image'].shape)}  test: {tuple(data['test'].shape)}")
    log(f"KNN: image {tuple(data['image_knn'].shape)}, text {tuple(data['text_knn'].shape)}")
    with TemporaryDirectory(dir=ROOT/'.runtime/tmp') as folder:
        from pathlib import Path
        path=Path(folder)
        result=train_one(data,'cpu',512,42,path,log)
        pred=np.load(path/'b512_s42/clusters_by_epoch.npy')
        old=np.load(main/'b512_s42/clusters_by_epoch.npy')
        assert pred.shape==old.shape==(20,10000)
        np.save(out/'rerun_predictions.npy',pred)
        log(f'Matching raw assignments: {np.sum(pred==old)}/{pred.size}')
        assert np.array_equal(pred,old)
    sys.exit()
log('Pairing control | full test split | CPU | KMeans n_init=10')
x=np.load(ROOT/json.loads((base/'experiment.json').read_text(encoding='utf8'))['cache'])
t=np.load(base/'test_text.npy')
assert x.shape==t.shape==(10000,512)
_,_,y=dataset(10000,42)
idx=np.arange(len(x))
def mismatch(seed):
    r=np.random.default_rng(seed)
    while True:
        q=r.permutation(len(x))
        if not (idx==q).any():return q
rows=[]
for name,shuffle in [('copy',0),('paired',0),('shuffled',101),('shuffled',102),('shuffled',103)]:
    perm=mismatch(shuffle) if shuffle else idx
    z=fuse(x,x if name=='copy' else t[perm],.5)
    assert z.shape==(10000,1024)
    for seed in [42,123,2026]:
        clusters=predict(z,seed)
        metrics,aligned,_=score(y,clusters)
        if name=='paired':
            old=np.loadtxt(base/f'tac_s{seed}.csv',delimiter=',',skiprows=1,dtype=int)
            assert np.array_equal(aligned,old[:,3])
        row=dict(method=name,permutation=shuffle,seed=seed,**metrics)
        rows.append(row)
        np.savez_compressed(out/f'{name}_{shuffle}_{seed}.npz',index=idx,perm=perm,cluster=clusters,truth=y,aligned=aligned)
        with (out/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        log(f'{name:8s} shuffle={shuffle} seed={seed}  correct={metrics["correct"]}/10000')
for name in ['copy','paired','shuffled']:
    subset=[r for r in rows if r['method']==name]
    log(f'{name} n={len(subset)} '+str({k:round(np.mean([r[k] for r in subset])*100,5) for k in ['ACC','NMI','ARI']}))
