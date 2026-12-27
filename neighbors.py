"""CIFAR-10 train-only top-50 search. No class labels enter this module."""
import sys, time, argparse, hashlib, json
from pathlib import Path
from datetime import datetime
sys.dont_write_bytecode=True
from src.core import ROOT, torch, np, setup

def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()

def source_dir(path=None):
    if path: return ROOT/path
    choices=[p.parent for p in (ROOT/'results').glob('tac_p1_*/experiment.json')
             if (p.parent/'train_text.npy').is_file()]
    if not choices: raise FileNotFoundError('Run python tac_no_train.py --sweep first')
    return max(choices)

def inputs(source):
    meta=json.loads((source/'experiment.json').read_text(encoding='utf8'))
    paths={'image':(ROOT/meta['center_cache']).parent/'train.npy',
           'text':source/'train_text.npy','test':ROOT/meta['cache']}
    arrays={}
    hashes={}
    for key,path in paths.items():
        v=np.load(path,allow_pickle=False)
        hashes[key]=digest(v)
        if key!='text' and hashes[key]!=meta['train_sha256' if key=='image' else 'test_sha256']:
            raise ValueError('Feature digest mismatch: '+key)
        if v.shape!=(10000 if key=='test' else 50000,512) or v.dtype!=np.float32 or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
            raise ValueError('Invalid feature matrix: '+key)
        arrays[key]=torch.from_numpy(v)
    return arrays,hashes

def cache_for(hashes):
    return ROOT/'cache'/('knn50_'+hashes['image'][:12]+'_'+hashes['text'][:12])

@torch.inference_mode()
def mine(x,log,chunk=512):
    indices=torch.empty((len(x),50),dtype=torch.int32)
    for i in range(0,len(x),chunk):
        block=x[i:i+chunk]@x.T
        local=torch.arange(len(block))
        block[local,i+local]=-torch.inf
        indices[i:i+len(block)]=block.topk(50,dim=1,sorted=True).indices
        if i%(20*chunk)==0 or i+len(block)==len(x): log(f'{i+len(block)}/{len(x)}')
        del block
    return indices.numpy()

def audit(x,idx):
    n=len(x)
    assert idx.shape==(n,50) and idx.min()>=0 and idx.max()<n
    assert not np.any(idx==np.arange(n)[:,None])
    assert (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
    # Independent double-precision full search for 32 fixed queries; allow near-ties.
    test=np.random.default_rng(441).choice(n,32,replace=False)
    ref=x.numpy().astype('float64')
    matrix=ref[test]@ref.T
    matrix[np.arange(len(test)),test]=-np.inf
    gold=np.sort(np.partition(matrix,-50,axis=1)[:,-50:],axis=1)
    got=np.sort(np.take_along_axis(matrix,idx[test],axis=1),axis=1)
    error=float(np.abs(gold-got).max())
    if error>5e-6: raise ValueError(error)
    return error

def prepare(source,threads):
    env=setup(42,threads,'cpu')
    data,hashes=inputs(source)
    out=cache_for(hashes)
    out.mkdir(exist_ok=True)
    def log(line):
        s=f'{datetime.now().isoformat(timespec="seconds")}  {line}'
        print(s,flush=True)
        with (out/'neighbors.log').open('a',encoding='utf8') as f: print(s,file=f)
    log(f'{source} -> {out}')
    manifest={'features':hashes,'env':env,'k':50,'metric':'inner product, normalized inputs','self_excluded':True}
    for name in ['image','text']:
        before=time.perf_counter()
        p=out/(name+'.npy')
        log(f'{name} cached={p.exists()}')
        idx=np.load(p) if p.exists() else mine(data[name],log)
        error=audit(data[name],idx)
        if not p.exists():
            tmp=p.with_suffix('.part')
            with tmp.open('wb') as f: np.save(f,idx,allow_pickle=False)
            tmp.replace(p)
        manifest[name]={'index_sha256':digest(idx),'max_error_32_checks':error,'seconds':time.perf_counter()-before}
        log(f'{name}: {idx.shape}, verified, max score error {error:.3g}')
    (out/'knn.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    log('Ready for training')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source')
    p.add_argument('--threads',type=int,default=6)
    a=p.parse_args()
    prepare(source_dir(a.source),a.threads)
