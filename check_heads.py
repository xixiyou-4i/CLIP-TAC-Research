"""Audit training outputs against original test labels and reload all saved state dicts."""
import argparse, sys, csv, json, hashlib
from datetime import datetime
sys.dont_write_bytecode=True
from src.core import ROOT,setup,np,torch,dataset
from src.heads import Heads
from train_heads import graph
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score

def read(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def verify(out):
    setup(42,2,'cpu')
    cfg=json.loads((out/'settings.json').read_text(encoding='utf8'))
    source=ROOT/cfg['source']
    data,meta=graph(source)
    assert cfg['knn']['features']==meta['features']
    for key in ('image','text'):
        assert cfg['knn'][key]['index_sha256']==meta[key]['index_sha256']
    _,_,y=dataset(10000,42)
    scores=read(out/'scores.csv')
    want={(b,s) for b in cfg['batches'] for s in cfg['seeds']}
    assert len(scores)==len(want) and {(int(r['batch']),int(r['seed'])) for r in scores}==want
    checks={}
    model=Heads().eval()
    assert sum(p.numel() for p in model.parameters())==cfg['trainable']
    for row in scores:
        b,s=int(row['batch']),int(row['seed'])
        case=out/f'b{b}_s{s}'
        hist=read(case/'epochs.csv')
        all_pred=np.load(case/'clusters_by_epoch.npy')
        assert len(hist)==20 and all_pred.shape==(20,10000)
        for e,(values,pred) in enumerate(zip(hist,all_pred),1):
            assert int(values['epoch'])==e and int(values['steps'])==e*(50000//b)
            components=[float(values[k]) for k in ('distill','consistency','entropy')]
            expected=components[0]+components[1]-cfg['alpha']*components[2]
            assert np.isfinite(expected) and abs(expected-float(values['loss']))<1e-4
            cm=np.zeros((10,10),dtype=int)
            np.add.at(cm,(y,pred),1)
            i,j=linear_sum_assignment(-cm)
            correct=int(cm[i,j].sum())
            metrics=(correct/10000,normalized_mutual_info_score(y,pred),adjusted_rand_score(y,pred))
            assert int(values['correct'])==correct
            np.testing.assert_allclose(metrics,[float(values[k]) for k in ('ACC','NMI','ARI')],atol=1e-10)
        assert int(row['correct'])==correct and int(row['epoch'])==20 and int(row['steps'])==int(hist[-1]['steps'])
        np.testing.assert_allclose(metrics,[float(row[k]) for k in ('ACC','NMI','ARI')],atol=1e-10)
        ix,truth,k,a=np.loadtxt(case/'predictions.csv',delimiter=',',skiprows=1,unpack=True,dtype=int)
        assert np.array_equal(ix,np.arange(len(y))) and np.array_equal(y,truth) and np.array_equal(k,pred)
        pairs=np.unique(np.stack([k,a],axis=1),axis=0)
        assert len(pairs)==len(np.unique(k))==len(np.unique(a))
        aligned=np.zeros((10,10),int)
        np.add.at(aligned,(y,a),1)
        assert int(np.trace(aligned))==correct
        np.testing.assert_array_equal(aligned,np.loadtxt(case/'confusion.csv',delimiter=','))
        assert (case/'epoch_20.pt').is_file()
        for path in sorted(case.glob('epoch_*.pt')):
            epoch=int(path.stem.split('_')[-1])
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            with torch.inference_mode():
                labels=torch.cat([model.image(x).argmax(1) for x in data['test'].split(512)]).numpy()
            np.testing.assert_array_equal(all_pred[epoch-1],labels)
            checks[str(path.relative_to(out))]=hashlib.sha256(path.read_bytes()).hexdigest()
        print('PASS',case.name,'all epochs and checkpoints, correct',correct,flush=True)
    audit=dict(verified=datetime.now().astimezone().isoformat(),runs=len(scores),epochs=20*len(scores),
               weights_checked=len(checks),weight_file_sha256=checks)
    (out/'verified.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('PASS',len(scores),'cases,',len(scores)*20,'epochs,',len(checks),'reloaded checkpoints')

def latest():
    candidates=[p.parent for p in (ROOT/'results').glob('heads_*/train.log')
                if 'All scheduled 20-epoch runs finished.' in p.read_text(encoding='utf8')]
    if not candidates: raise FileNotFoundError('No finished head training')
    return max(candidates)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    a=p.parse_args()
    verify(ROOT/a.run if a.run else latest())
