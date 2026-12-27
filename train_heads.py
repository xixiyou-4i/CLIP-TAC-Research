"""Train TAC projection heads. Fixed 20 epochs, no test-based stopping."""
import sys, argparse, time, csv, json
from datetime import datetime
sys.dont_write_bytecode=True
from neighbors import ROOT, setup, inputs, source_dir, cache_for, digest, np, torch
from src.heads import Heads,Objective
from src.tac import score

def table(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

def write_json(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')

def graph(source):
    data,hashes=inputs(source)
    path=cache_for(hashes)
    if not (path/'knn.json').exists(): raise FileNotFoundError('Run neighbors.py for this source first')
    meta=json.loads((path/'knn.json').read_text(encoding='utf8'))
    assert hashes==meta['features']
    for name in ['image','text']:
        idx=np.load(path/(name+'.npy'))
        assert digest(idx)==meta[name]['index_sha256']
        data[name+'_knn']=torch.from_numpy(idx).long()
    return data,meta

def init(seed,device):
    torch.manual_seed(seed)
    return Heads().to(device)

def sample(seed,epoch,graphs):
    # Same permutation and per-row neighbor draws across all batch sizes.
    rng=np.random.default_rng([seed,epoch])
    perm=torch.from_numpy(rng.permutation(50000)).long()
    cols=rng.integers(0,50,size=(2,50000))
    t=graphs['text_knn'][perm,torch.from_numpy(cols[0])]
    x=graphs['image_knn'][perm,torch.from_numpy(cols[1])]
    return perm,t,x

@torch.inference_mode()
def predict(net,test):
    net.eval()
    return torch.cat([net.image(part).argmax(1) for part in test.split(512)]).cpu().numpy()

def train_one(data,device,batch,seed,out,log,objective=Objective):
    case=out/f'b{batch}_s{seed}'
    case.mkdir(exist_ok=True)
    net=init(seed,device)
    params=sum(p.numel() for p in net.parameters())
    assert params==537620
    criterion=objective().to(device)
    optim=torch.optim.Adam(net.parameters(),lr=.001,betas=(.9,.99))
    count=50000//batch
    history=[]
    preds=[]
    start=time.perf_counter()
    log(f'Batch {batch}, seed {seed}, {params:,} trainable parameters, {count} steps/epoch')
    for epoch in range(1,21):
        tic=time.perf_counter()
        net.train()
        total=torch.zeros(4,device=device,dtype=torch.float64)
        perm,nt,ni=[v.to(device) for v in sample(seed,epoch,data)]
        for i in range(0,count*batch,batch):
            r=slice(i,i+batch)
            p=perm[r]
            optim.zero_grad(set_to_none=True)
            t,x=net(data['text'].index_select(0,p),data['image'].index_select(0,p))
            tn,xn=net(data['text'].index_select(0,nt[r]),data['image'].index_select(0,ni[r]))
            losses=criterion(t,x,tn,xn)
            losses[0].backward()
            optim.step()
            total+=torch.stack(losses).detach()
        loss,d,c,h=(total/count).cpu().tolist()
        if not np.all(np.isfinite([loss,d,c,h])): raise ValueError('Nonfinite training loss')
        preds.append(predict(net,data['test']))
        history.append(dict(epoch=epoch,steps=count*epoch,loss=loss,distill=d,consistency=c,
                            entropy=h,seconds=time.perf_counter()-tic))
        table(case/'loss.csv',history)
        if epoch==20 or (batch==512 and seed==42 and epoch%5==0):
            torch.save(net.state_dict(),case/f'epoch_{epoch:02d}.pt')
        if epoch==1 or epoch%5==0: log(f'B{batch} S{seed} epoch {epoch:02d}/20 loss {loss:.5f} elapsed {time.perf_counter()-start:.1f}s')
    np.save(case/'clusters_by_epoch.npy',np.asarray(preds,dtype=np.int16),allow_pickle=False)
    # Test labels are read exclusively in evaluation, after all updates for this case.
    from src.core import dataset
    _,_,y=dataset(10000,42)
    for row,pred in zip(history,preds):
        metrics,aligned,mat=score(y,pred)
        row.update(metrics)
    table(case/'epochs.csv',history)
    np.savetxt(case/'confusion.csv',mat,fmt='%d',delimiter=',')
    np.savetxt(case/'predictions.csv',np.stack([np.arange(10000),y,pred,aligned],axis=1),
               fmt='%d',delimiter=',',header='test_index,true_label,cluster,aligned_label',comments='')
    result=dict(batch=batch,seed=seed,epoch=20,steps=count*20,images_per_epoch=count*batch,
                **metrics,final_loss=loss,seconds=time.perf_counter()-start)
    write_json(case/'final.json',result)
    log(f'B{batch} S{seed} final ACC {metrics["correct"]}/10000 NMI {metrics["NMI"]:.5f} ARI {metrics["ARI"]:.5f}')
    return result

def run(a,objective=Objective):
    env=setup(42,a.threads,a.device)
    torch.use_deterministic_algorithms(True)
    src=source_dir(a.source)
    data,meta=graph(src)
    out=ROOT/'results'/(('heads_' if objective is Objective else 'simplified_')+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    config=dict(env=env,source=str(src.relative_to(ROOT)),knn=meta,epochs=20,batches=a.batches,
        seeds=a.seeds,topk=50,tau=.5,alpha=5.,optimizer='Adam',lr=.001,betas=[.9,.99],drop_last=True,
        trainable=537620,objective=objective.__name__,primary='batch=512, epoch=20' if objective is Objective else 'batch=64, epoch=20',test_head='image',training_labels=False)
    write_json(out/'settings.json',config)
    def log(msg):
        line=f'{datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line,flush=True)
        with (out/'train.log').open('a',encoding='utf8') as f: print(line,file=f)
    log(f'Run {out} using {src.name}, device {env["device"]}, threads {a.threads}')
    for key in ['image','text','test']: data[key]=data[key].to(env['device'])
    results=[]
    for seed in a.seeds:
        for batch in a.batches:
            results.append(train_one(data,env['device'],batch,seed,out,log,objective))
            table(out/'scores.csv',results)
    log('All scheduled 20-epoch runs finished.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026])
    p.add_argument('--batches',type=int,nargs='+',choices=[64,128,256,512],default=[512,256,128,64])
    run(p.parse_args())
