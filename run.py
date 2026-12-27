"""CLIP + K-means baseline on the CIFAR-10 test split."""
import argparse, json, sys, time, csv
from datetime import datetime
sys.dont_write_bytecode = True
from src.core import ROOT, setup, dataset, encode, np, psutil
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, confusion_matrix
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['debug','small'],default='debug',help='debug: 1,000 test images. small: all 10,000 test images')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    parser.add_argument('--refresh',action='store_true',help='Force a fresh CLIP timing run')
    args=parser.parse_args()
    n=1000 if args.mode=='debug' else 10000
    run=ROOT/'results'/f"{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run.mkdir(parents=True)
    with (run/'run.log').open('w',encoding='utf8') as out:
        class Tee:
            def write(self,s):
                sys.__stdout__.write(s)
                out.write(s)
            def flush(self):
                sys.__stdout__.flush()
                out.flush()
        sys.stdout=Tee()
        try:
            experiment(args,n,run)
        except Exception:
            import traceback
            traceback.print_exc(file=out)
            raise
        finally:
            sys.stdout=sys.__stdout__

def experiment(args,n,run):
    start=time.perf_counter()
    info=setup(args.seed,args.threads,args.device)
    info.update(dataset='CIFAR-10 test',n=n,mode=args.mode,clusters=10,n_init=10,
                algorithm='KMeans (Lloyd), L2-normalized inputs',command=sys.argv[1:])
    print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)
    ids,images,y=dataset(n,args.seed)
    X=encode(images,ids,info,args.batch,args.refresh)
    assert X.shape==(n,512) and np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-4)
    tick=time.perf_counter()
    with threadpool_limits(limits=min(4,args.threads)):
        pred=KMeans(n_clusters=10,random_state=args.seed,n_init=10,algorithm='lloyd').fit_predict(X)
    info['clustering_seconds']=round(time.perf_counter()-tick,3)
    # Labels only enter after clustering. Align cluster IDs for ACC and the confusion matrix.
    cm=confusion_matrix(y,pred,labels=np.arange(10))
    rows,cols=linear_sum_assignment(-cm)
    mapping=np.empty(10,dtype=int)
    mapping[cols]=rows
    aligned=mapping[pred]
    info.update(correct=int((aligned==y).sum()),ACC=float(np.mean(aligned==y)),
                NMI=float(normalized_mutual_info_score(y,pred)),ARI=float(adjusted_rand_score(y,pred)),
                seconds_before_plots=round(time.perf_counter()-start,3))
    mem=psutil.Process().memory_info()
    info['peak_working_set_MiB']=round(getattr(mem,'peak_wset',mem.rss)/2**20,1)
    with (run/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['test_index','true_label','cluster','aligned_label'])
        w.writerows(zip(ids,y,pred,aligned))
    (run/'metrics.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print(f"ACC {info['correct']}/{n} = {info['ACC']:.2%} | NMI {info['NMI']:.2%} | ARI {info['ARI']:.2%}",flush=True)
    print('Results:',run,flush=True)
    from src.plot import report
    report(run,images,y,aligned,info)
    print('Done.',flush=True)

if __name__=='__main__':
    main()
