"""Tiny ImageNet 200-class extension of Text-Aided Clustering (Li et al., ICML 2024)."""
import os,sys,zipfile,io,csv,time,hashlib,json,platform,subprocess,random
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT.parent/'vendor'))
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch,torchvision
from torch import nn
from torch.nn import functional as F
from PIL import Image
import clip
from evaluate import score,verify
DEV='cuda'
P=['a photo of the {}.', 'itap of a {}.', 'a bad photo of the {}.', 'a origami {}.',
   'a photo of the large {}.', 'a {} in a video game.', 'art of the {}.']
files={'tiny-imagenet-200.zip':'6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821',
       'ViT-B-32.pt':'40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af',
       'WordNetNouns.csv':'deff9dec810a2ff5c8012c61b5e052e7ba5e62476da9acb6ce8e68df01fd8e5d'}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(msg):
    s=datetime.now().isoformat(timespec='seconds')+'  '+msg
    print(s,flush=True)
    with (out/'run.log').open('a',encoding='utf8') as f:print(s,file=f)
def save(path,a):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.save(f,a,allow_pickle=False)
    tmp.replace(path)
def put(path,obj):
    tmp=path.with_suffix('.temp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(path)
def gpuinfo():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available. Check nvidia-smi and install a CUDA enabled PyTorch. CPU fallback disabled.')
    x=torch.randn(512,512,device='cuda')
    if not torch.isfinite(x@x).all():raise RuntimeError('GPU test failed')
    y=torch.randn(2,3,224,224,device='cuda',dtype=torch.float16)
    assert F.conv2d(y,torch.ones(2,3,32,32,device='cuda',dtype=y.dtype),stride=32).shape==(2,2,7,7)
    torch.cuda.synchronize()
    try:
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    except Exception:driver='not available'
    card=torch.cuda.get_device_properties(0)
    return dict(device=card.name,capability=torch.cuda.get_device_capability(),memory_mib=card.total_memory//1048576,
                cuda=torch.version.cuda,driver=driver)
def paths():
    with zipfile.ZipFile('inputs/tiny-imagenet-200.zip') as z:
        train=sorted(k for k in z.namelist() if k.startswith('tiny-imagenet-200/train/') and k.endswith('.JPEG'))
        val=sorted(k for k in z.namelist() if k.startswith('tiny-imagenet-200/val/images/') and k.endswith('.JPEG'))
    assert len(train)==100000 and len(val)==10000
    np.random.default_rng(310).shuffle(train)
    if smoke:
        # only for local pipeline verification, not for scoring
        return train[:96],val[:48]
    return train,val
def labels(val):
    with zipfile.ZipFile('inputs/tiny-imagenet-200.zip') as z:
        ids=sorted(z.read('tiny-imagenet-200/wnids.txt').decode().split())
        a=dict(l.split()[:2] for l in z.read('tiny-imagenet-200/val/val_annotations.txt').decode().splitlines())
    y=np.array([ids.index(a[k.split('/')[-1]]) for k in val])
    if not smoke:
        assert len(ids)==200 and np.all(np.bincount(y,minlength=200)==50)
        (out/'classes.txt').write_text('\n'.join(ids),encoding='utf8')
    return y
def enc(name,n,compute):
    start=time.perf_counter()
    path=cache/(name+'.npy')
    def check(v,m):
        if v.shape!=(m,512) or not np.allclose(np.linalg.norm(v,axis=1),1,atol=5e-4):raise ValueError('Invalid features: '+name)
        return v
    if path.exists():
        log(name+' reuse completed features')
        return check(np.load(path),n)
    tmp=np.empty((n,512),np.float32)
    for i in range(0,n,2048):
        j=min(n,i+2048)
        block=cache/f'{name}_{i:06}.npy'
        if block.exists():v=np.load(block)
        else:
            v=compute(i,j)
            check(v,j-i)
            save(block,v)
        tmp[i:j]=check(v,j-i)
        log(f'{name} {j}/{n}  elapsed={time.perf_counter()-start:.1f}s')
    save(path,tmp)
    return tmp
@torch.no_grad()
def encode(train,val):
    model,prep=clip.load('inputs/ViT-B-32.pt',device=DEV,jit=False)
    model.eval()
    b=8 if smoke else 64
    with zipfile.ZipFile('inputs/tiny-imagenet-200.zip') as z:
        def images(seq,i,j):
            parts=[]
            for a in range(i,j,b):
                batch=[]
                for path in seq[a:min(j,a+b)]:
                    with Image.open(io.BytesIO(z.read(path))) as im:batch.append(prep(im.convert('RGB')))
                parts.append(F.normalize(model.encode_image(torch.stack(batch).to(DEV)).float()).cpu())
            return torch.cat(parts).numpy()
        X=enc('train',len(train),lambda i,j:images(train,i,j))
        V=enc('val',len(val),lambda i,j:images(val,i,j))
    with open('inputs/WordNetNouns.csv',encoding='utf-8-sig') as f:rows=[r['word'] for r in csv.DictReader(f)]
    if smoke:rows=rows[:64]
    unique=list(dict.fromkeys(rows))
    if not smoke:assert (len(rows),len(unique))==(146347,119034)
    lookup={w:i for i,w in enumerate(unique)}
    back=np.array([lookup[w] for w in rows])
    def sentences(tok):
        end=tok.argmax(-1)
        length=int(end.max())+1
        ids=tok[:,:length].to(DEV)
        x=model.token_embedding(ids).to(model.dtype)+model.positional_embedding[:length].to(model.dtype)
        layers=model.transformer.resblocks
        masks=[p.attn_mask for p in layers]
        try:
            for layer,mask in zip(layers,masks):layer.attn_mask=mask[:length,:length]
            x=model.transformer(x.permute(1,0,2)).permute(1,0,2)
        finally:
            for layer,mask in zip(layers,masks):layer.attn_mask=mask
        x=model.ln_final(x).type(model.dtype)
        return F.normalize((x[torch.arange(len(x),device=DEV),end.to(DEV)]@model.text_projection).float())
    sample=clip.tokenize([P[0].format(w) for w in unique[::max(1,len(unique)//12)][:12]],truncate=True)
    similarity=(sentences(sample)*F.normalize(model.encode_text(sample.to(DEV)).float())).sum(1).min().item()
    log(f'Text truncation parity, minimum cosine={similarity:.6f}')
    if similarity<.998:raise RuntimeError('Text padding check failed')
    def text(i,j,prompt):
        tok=clip.tokenize([prompt.format(w) for w in unique[i:j]],truncate=True)
        order=tok.argmax(-1).argsort()
        batch=torch.empty(j-i,512)
        for ids in order.split(16 if smoke else 192):batch[ids]=sentences(tok[ids]).cpu()
        return batch.numpy()
    total=None
    for r,prompt in enumerate(P):
        v=enc('word'+str(r+1),len(unique),lambda i,j:text(i,j,prompt))
        if not r:
            one=v[back]
            total=v.copy()
        else:total+=v
    seven=F.normalize(torch.from_numpy(total)).numpy()[back]
    return X,V,rows,one,seven
def unit(x):return F.normalize(x,dim=1)
def tensor(x):return torch.from_numpy(x).to(DEV)
def km(x,k,seed,restarts,sphere):
    # Euclidean Lloyd on val. Unit-length centers only during train-set noun selection.
    gen=torch.Generator(device=DEV).manual_seed(seed)
    winner=None
    for r in range(restarts):
        c=x[torch.randperm(len(x),generator=gen,device=DEV)[:k]]
        prev=None
        for step in range(6 if smoke else (100 if sphere else 300)):
            dist=c.square().sum(1)-2*(x@c.T)
            cost,ids=dist.min(1)
            if prev is not None and torch.equal(ids,prev):break
            prev=ids
            sums=torch.zeros_like(c).index_add_(0,ids,x)
            sizes=torch.bincount(ids,minlength=k)
            empty=sizes==0
            c=sums/sizes.clamp_min(1)[:,None]
            if empty.any():c[empty]=x[cost.topk(int(empty.sum())).indices]
            if sphere:c=unit(c)
        err,ids=(c.square().sum(1)-2*(x@c.T)).min(1)
        val=float(err.mean())
        if winner is None or val<winner[0]:winner=(val,c,ids)
    return winner[1],winner[2]
def retrieve(x,words):
    chunks=[]
    for block in x.split(512):
        chunks.append(unit(torch.softmax((block@words.T)/.005,1)@words))
    return torch.cat(chunks)
def select(w,c,names,key):
    v=tensor(w)
    conf,group=torch.cat([torch.softmax(t@c.T,1) for t in v.split(2048)]).max(1)
    g=group.cpu().numpy()
    p=conf.cpu().numpy()
    ids=[]
    for i in range(len(c)):
        a=np.flatnonzero(g==i)
        ids.extend(a[np.argsort(-p[a],kind='stable')[:5]])
    ids=sorted(ids)
    with (out/(key+'_words.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['index','word','center','confidence'])
        for j in ids:writer.writerow([j,names[j],g[j],p[j]])
    log(f'{key}: selected {len(ids)} rows, {len(set(names[j] for j in ids))} unique')
    return v[ids]
def graph(x,label):
    groups=[]
    for i in range(0,len(x),256):
        dots=x[i:i+256]@x.T
        idx=torch.arange(len(dots),device=DEV)
        dots[idx,i+idx]=-torch.inf
        groups.append(dots.topk(50,1).indices)
        if i%20480==0:log(f'{label} neighbor search {i}/{len(x)}')
    ids=torch.cat(groups)
    assert not (ids==torch.arange(len(x),device=DEV)[:,None]).any()
    assert (ids.sort(1).values.diff(dim=1)>0).all()
    q=np.random.default_rng(541).choice(len(x),8,replace=False)
    dots=x[q]@x.T
    dots[torch.arange(len(q),device=DEV),torch.as_tensor(q,device=DEV)]=-torch.inf
    assert (dots.gather(1,ids[q]).sort().values-dots.topk(50).values.sort().values).abs().max()<1e-4
    log(label+' KNN verified '+str(tuple(ids.shape)))
    return ids

"""Two cluster heads and TAC losses, following Li et al., ICML 2024."""
import torch
from torch import nn
from torch.nn import functional as F

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        def branch():
            return nn.Sequential(nn.Linear(512,512), nn.BatchNorm1d(512), nn.ReLU(),
                                 nn.Linear(512,K), nn.Softmax(dim=1))
        self.text=branch()
        self.image=branch()
        for b in (self.text,self.image):
            for i in (0,3):
                nn.init.trunc_normal_(b[i].weight,std=0.02)

    def forward(self,txt,img):
        return self.text(txt),self.image(img)

def entropy(p):
    marginal=p.mean(0).clamp_min(1e-9)
    return -(marginal*marginal.log()).sum()

class Objective(nn.Module):
    def __init__(self,tau=5.0,alpha=5.):
        super().__init__()
        self.tau=tau
        self.alpha=alpha
        self.register_buffer('diagonal',torch.eye(2*K,dtype=torch.bool))
        self.register_buffer('positive',(torch.arange(2*K)+K)%(2*K))

    def distill(self,a,b):
        # Each row represents a class profile across a batch. Exclude self,
        # with one positive and 2*K-2 other classes from the two branches.
        u=F.normalize(torch.cat((a.T,b.T)),dim=1)
        sim=(u@u.T)/self.tau
        return F.cross_entropy(sim.masked_fill(self.diagonal,-torch.inf),self.positive)

    def forward(self,t,x,tn,xn):
        dist=self.distill(x,tn)+self.distill(t,xn)
        agreement=(t*x).sum(1).clamp(0,1)
        consistent=F.binary_cross_entropy(agreement,torch.ones_like(agreement))
        ent=entropy(t)+entropy(x)
        return dist+consistent-self.alpha*ent,dist,consistent,ent

def train(x,t,v,gi,gt,seed):
    torch.manual_seed(seed)
    net=Heads().to(DEV)
    obj=Objective().to(DEV)
    opt=torch.optim.Adam(net.parameters(),lr=.001,betas=(.9,.99))
    batch=32 if smoke else 8192
    epochs=2 if smoke else 100
    count=len(x)//batch
    start=time.perf_counter()
    with (out/f'epochs_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['epoch','updates','loss','distill','consistency','entropy','seconds'])
        for epoch in range(1,epochs+1):
            total=torch.zeros(4,device=DEV)
            order=torch.randperm(len(x),device=DEV)
            for p in order[:count*batch].split(batch):
                a=gi[p,torch.randint(50,(batch,),device=DEV)]
                b=gt[p,torch.randint(50,(batch,),device=DEV)]
                opt.zero_grad(set_to_none=True)
                losses=obj(*net(t[p],x[p]),*net(t[b],x[a]))
                losses[0].backward()
                opt.step()
                total+=torch.stack(losses).detach()
            vals=(total/count).tolist()
            if not np.isfinite(vals).all():raise RuntimeError('Nonfinite losses')
            w.writerow([epoch,epoch*count,*vals,time.perf_counter()-start]);f.flush()
            if epoch==1 or epoch%5==0:log(f'Seed {seed} epoch {epoch}/{epochs} loss={vals[0]:.5f}')
    path=out/f'heads_{seed}.pt'
    torch.save({key:value.cpu() for key,value in net.state_dict().items()},path)
    @torch.no_grad()
    def predict(m):
        m.eval()
        return torch.cat([m.image(u).argmax(1) for u in v.split(2048)]).cpu().numpy()
    pred=predict(net)
    check=Heads().to(DEV)
    check.load_state_dict(torch.load(path,map_location=DEV,weights_only=True))
    assert np.array_equal(pred,predict(check))
    return pred

def main():
    global DEV,smoke,out,cache,K
    import argparse,shutil
    ap=argparse.ArgumentParser()
    options=ap.add_mutually_exclusive_group()
    for arg in ['--smoke','--pilot','--check']:options.add_argument(arg,action='store_true')
    args=ap.parse_args()
    DEV='cpu' if args.smoke else 'cuda'
    smoke=args.smoke or args.pilot
    K=8 if smoke else 200
    mode='cpu_test' if args.smoke else ('cuda_test' if args.pilot else 'formal')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    info=dict(device='CPU: test only') if args.smoke else gpuinfo()
    print(info,flush=True)
    if args.check:return
    start=time.perf_counter()
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=ROOT/('tests' if smoke else 'runs')/(mode+'_'+stamp)
    out.mkdir(parents=True)
    fingerprint=digest(ROOT/'experiment.py')[:12]
    cache=ROOT/'cache'/(mode+'_'+fingerprint)
    cache.mkdir(parents=True,exist_ok=True)
    log('Mode: '+mode+'  '+str(info))
    for name,h in files.items():
        if digest(ROOT/'inputs'/name)!=h:raise RuntimeError('File checksum mismatch: '+name)
        log('SHA256 OK '+name)
    tr,va=paths()
    seeds=[42,123] if smoke else [42,123,2026]
    config=dict(**info,mode=mode,train=len(tr),val=len(va),k=K,seeds=seeds,files=files,
        python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
        numpy=np.__version__,prompts=P,centers=8 if smoke else 333,center_seed=42,
        top_words=5,knn=50,temperature=.005,distill_temperature=5,alpha=5,lr=.001,
        epochs=2 if smoke else 100,batch=32 if smoke else 8192,labels_used_for_training=False)
    put(out/'config.json',config)
    for name in ('experiment.py','evaluate.py'):shutil.copyfile(ROOT/name,out/name)
    log('Encoding images and prompt ensembles')
    X,V,rows,one,seven=encode(tr,va)
    log('Training-set spherical centers')
    x,v=tensor(X),tensor(V)
    c,_=km(x,config['centers'],42,2,True)
    save(out/'centers.npy',c.cpu().numpy())
    w1=select(one,c,rows,'single')
    w7=select(seven,c,rows,'seven')
    results={}
    for name,z in [('image',v),('single',unit(torch.cat([v,retrieve(v,w1)],1))),
                   ('seven',unit(torch.cat([v,retrieve(v,w7)],1)))]:
        for s in seeds:
            log(f'Validation K-means: {name} seed={s}')
            results[f'{name}_{s}']=km(z,K,s,2 if smoke else 10,False)[1].cpu().numpy()
    t=retrieve(x,w7)
    gi=graph(x,'image')
    gt=graph(t,'text')
    for s in seeds:results[f'trained_{s}']=train(x,t,v,gi,gt,s)
    if DEV=='cuda':torch.cuda.synchronize()
    if smoke:
        assert len(results)==8 and all(z.shape==(48,) for z in results.values())
        np.savez(out/'predictions.npz',truth=np.arange(len(va))%K,**results)
        verify(out,fixture=True)
        log('TEST ONLY: pipeline passed. No experiment scores or return archive generated.')
        return
    y=labels(va)
    (out/'val_order.txt').write_text('\n'.join(va),encoding='utf8')
    np.savez_compressed(out/'predictions.npz',truth=y,**results)
    verify(out,create=True)
    verify(out)
    put(out/'runtime.json',dict(seconds=time.perf_counter()-start,
        allocated_peak_mib=torch.cuda.max_memory_allocated()/1048576,
        reserved_peak_mib=torch.cuda.max_memory_reserved()/1048576))
    log('All predictions, saved heads and scores checked.')
    send=ROOT/('RETURN_'+stamp+'.zip')
    tmp=send.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():z.write(f,f.name)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(send)
    print('Saved results: '+send.name,flush=True)
if __name__=='__main__':main()
