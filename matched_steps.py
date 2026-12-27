"""Secondary comparison at step 1940 using the exact learning trajectory of each main run."""
import sys,time,argparse
sys.dont_write_bytecode=True
from train_heads import graph,init,sample,predict,table,torch,np,setup,ROOT,json,score,Objective
from src.core import dataset
from check_heads import read,latest

def pending(out,cfg,follow):
    total=len(cfg['seeds'])*len(cfg['batches'])
    done=0
    deadline=time.monotonic()+7200
    while done<total:
        rows=read(out/'scores.csv') if (out/'scores.csv').exists() else []
        if len(rows)>done:
            yield rows[done]
            done+=1
        elif follow and time.monotonic()<deadline:
            time.sleep(8)
        else:
            raise RuntimeError('Finish the primary runs before the matched-step comparison')

def main(out,follow):
    cfg=json.loads((out/'settings.json').read_text(encoding='utf8'))
    setup(42,cfg['env']['threads'],'cpu')
    torch.use_deterministic_algorithms(True)
    assert cfg['env']['device']=='cpu' and 512 in cfg['batches']
    data,_=graph(ROOT/cfg['source'])
    _,_,y=dataset(10000,42)
    limit=20*(50000//512)
    rows=[]
    for row in pending(out,cfg,follow):
        b,seed=int(row['batch']),int(row['seed'])
        case=out/f'b{b}_s{seed}'
        stored=np.load(case/'clusters_by_epoch.npy')
        if b==512:
            pred=stored[-1]
            checked=20
        else:
            model=init(seed,'cpu')
            model.train()
            objective=Objective()
            opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.99))
            steps=0
            checked=0
            for epoch in range(1,21):
                model.train()
                perm,nt,ni=sample(seed,epoch,data)
                for start in range(0,(50000//b)*b,b):
                    slice_=slice(start,start+b)
                    ix=perm[slice_]
                    opt.zero_grad(set_to_none=True)
                    t,x=model(data['text'].index_select(0,ix),data['image'].index_select(0,ix))
                    tn,xn=model(data['text'].index_select(0,nt[slice_]),data['image'].index_select(0,ni[slice_]))
                    objective(t,x,tn,xn)[0].backward()
                    opt.step()
                    steps+=1
                    if steps==limit: break
                pred=predict(model,data['test'])
                if steps%int(50000//b)==0:
                    np.testing.assert_array_equal(pred,stored[epoch-1])
                    checked+=1
                if steps==limit: break
            assert checked==limit//(50000//b)
        metrics,a,_=score(y,pred)
        rows.append(dict(batch=b,seed=seed,steps=limit,anchor_exposures=b*limit,
                         verified_epochs=checked,**metrics,epoch20_ACC=row['ACC']))
        np.save(case/'step1940.npy',pred,allow_pickle=False)
        table(out/'matched_steps.csv',rows)
        print('B',b,'seed',seed,'step',limit,'correct',metrics['correct'],'matched prefix epochs',checked,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run')
    p.add_argument('--follow',action='store_true')
    a=p.parse_args()
    main(ROOT/a.run if a.run else latest(),a.follow)
