"""CIFAR-10 TAC no-train, controlled comparison with the image baseline."""
import sys, csv, json, argparse, time, hashlib
from datetime import datetime
sys.dont_write_bytecode=True
from src.core import ROOT, np, dataset, setup, encode
from src.tac import spherical_centers,select_nouns,retrieve,fuse,predict,score
from encode_train import folder,save,check
from encode_words import words,text_folder,PROMPTS
from src.analysis_plots import draw

def write_csv(path,columns,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)

def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def load_matrix(directory,name,n):
    manifests=sorted(directory.glob('manifest_*.json'))
    if not manifests:
        raise RuntimeError(f'Finish encoding before running TAC: {directory}')
    meta=json.loads(manifests[-1].read_text(encoding='utf8'))
    X=np.load(directory/name,allow_pickle=False)
    check(X,n)
    if digest(X)!=meta['feature_sha256']:
        raise ValueError(f'Feature checksum failed for {name}')
    return X,meta['feature_sha256']

def prepare(args,info,log):
    ids,images,y=dataset(10000,42)
    x=encode(images,ids,info,16,False)
    check(x,10000)
    info['test_sha256']=digest(x)
    train,info['train_sha256']=load_matrix(folder(info),'train.npy',50000)
    vocab=words()
    text,info['text_sha256']=load_matrix(text_folder(info,args.prompts),'wordnet.npy',len(vocab))
    log(f'Loaded train {train.shape} test {x.shape} WordNet {text.shape}')
    cache=folder(info)/f"centers_{info['train_sha256'][:16]}_167_s42_r2_n100_v1.npz"
    if cache.exists():
        with np.load(cache,allow_pickle=False) as f:
            centers=f['centers']
            assignments=f['assignments']
            info['center_fit']=json.loads(f['stats'].item())
    else:
        centers,assignments,stats=spherical_centers(train)
        info['center_fit']=stats
        with cache.with_suffix('.part').open('wb') as f:
            np.savez(f,centers=centers,assignments=assignments,stats=json.dumps(stats))
        cache.with_suffix('.part').replace(cache)
    check(centers,167)
    info['center_cache']=str(cache.relative_to(ROOT))
    log(f"Spherical centers {centers.shape}  {info['center_fit']}")
    return x,y,train,text,vocab,centers

def run(args):
    start=time.perf_counter()
    info=setup(42,args.threads,args.device)
    out=ROOT/'results'/f"tac_p{args.prompts}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    def log(line):
        s=f'{datetime.now().isoformat(timespec="seconds")}  {line}'
        print(s,flush=True)
        with (out/'run.log').open('a',encoding='utf8') as f: print(s,file=f)
    seeds=[42,123,2026] if args.sweep else [42]
    info.update(method='TAC no-train',templates=PROMPTS[:args.prompts],train_n=50000,test_n=10000,
                centers=167,center_seed=42,top_per_center=5,tau=0.005,cluster_seeds=seeds,n_init=10,
                kmeans='scikit-learn Lloyd, K=10, test split',noun_permutation_seed=42)
    log(f'{out}  {info}')
    x,y,train,text,vocab,centers=prepare(args,info,log)
    np.save(out/'centers.npy',centers)
    rows=[]
    results={}
    def evaluate(name,size,nsel,weight,feature):
        for seed in seeds:
            t=time.perf_counter()
            pred=predict(feature,seed,min(4,args.threads))
            metrics,a,cm=score(y,pred)
            r=dict(method=name,candidates=size,selected=nsel,text_weight=weight,seed=seed,
                   **metrics,seconds=round(time.perf_counter()-t,4))
            rows.append(r)
            log(f"{name} seed {seed} ACC {metrics['correct']}/10000 NMI {metrics['NMI']:.5f} ARI {metrics['ARI']:.5f}")
            write_csv(out/f'{name}_s{seed}.csv',['test_index','true_label','cluster','aligned_label'],
                      zip(range(len(y)),y,pred,a))
            write_csv(out/'scores.csv',list(r),[item.values() for item in rows])
            if seed==42 and name in ('baseline','tac'):
                results[name]=(a,cm)
                np.savetxt(out/f'{name}_confusion.csv',cm,delimiter=',',fmt='%d')
    evaluate('baseline',0,0,0,x)
    ix,groups,conf=select_nouns(centers,text)
    info.update(vocabulary_rows=len(vocab),selected_rows=len(ix),selected_unique=len({vocab[i] for i in ix}))
    log(f"Full vocabulary: {len(ix)} selected rows, {info['selected_unique']} distinct strings")
    write_csv(out/'nouns.csv',['row_id','noun','center','confidence'],zip(ix,[vocab[i] for i in ix],groups,conf))
    nouns=text[ix]
    retrieved=retrieve(x,nouns)
    check(retrieved,10000)
    save(out/'test_text.npy',retrieved)
    evaluate('tac',len(vocab),len(ix),0.5,fuse(x,retrieved,0.5))
    if args.sweep:
        for w in [0.2,0.4,0.6,0.8,1.0]:
            evaluate(f'weight{int(100*w)}',len(vocab),len(ix),w,fuse(x,retrieved,w))
        order=np.random.default_rng(42).permutation(len(text))
        for size in [100,500,1000,5000,10000]:
            subset=order[:size]
            chosen,_,_=select_nouns(centers,text[subset])
            t=retrieve(x,text[subset[chosen]])
            evaluate(f'vocab{size}',size,len(chosen),0.5,fuse(x,t,0.5))
    # No label information enters the feature construction or K-means fit.
    save(out/'train_text.npy',retrieve(train,nouns))
    a,b=results['baseline'][0],results['tac'][0]
    info['recovered']=int(np.sum((a!=y)&(b==y)))
    info['regressed']=int(np.sum((a==y)&(b!=y)))
    info['seconds']=time.perf_counter()-start
    (out/'experiment.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    draw(out,rows,results['baseline'][1],results['tac'][1])
    from check_tac import verify
    verify(out)
    log(f"Completed and verified {len(rows)} runs in {time.perf_counter()-start:.2f} s")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prompts',type=int,choices=[1,7],default=1)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto',help='Select cached encoder features')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--sweep',action='store_true',help='Repeat final clustering with three seeds and vary text weight and vocabulary size')
    run(p.parse_args())
