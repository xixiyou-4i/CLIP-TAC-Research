"""Stage 2. Encode checked training batches without using labels. Reuse completed blocks."""
import sys, argparse, time, hashlib, pickle, zipfile, json
from datetime import datetime
sys.dont_write_bytecode=True
from src.core import ROOT, SHA, WEIGHT, MEMBER, CIFAR10, setup, clip, torch, np, Image

def save(path, array):
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.save(f,array,allow_pickle=False)
    tmp.replace(path)

def check(x,n):
    if x.shape != (n,512) or not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4):
        raise ValueError('Invalid features')

def model_for(device):
    with WEIGHT.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('CLIP weights failed verification')
    model,prep=clip.load(str(WEIGHT),device=device,jit=False)
    return model.eval(),prep

def folder(info):
    return ROOT/'cache'/f"train_{info['device']}_{SHA[:12]}_v1"

@torch.inference_mode()
def extract(args):
    info=setup(42,args.threads,args.device)
    out=folder(info)
    out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    elapsed=0
    fresh=0
    paths=[]
    model=None
    log=out/'process.log'
    def record(line):
        s=f'{datetime.now().isoformat(timespec="seconds")}  {line}'
        print(s,flush=True)
        with log.open('a',encoding='utf8') as f:
            print(s,file=f)
    record(f'{info} batch={args.batch}')
    with zipfile.ZipFile(ROOT/'data/CIFAR-10.zip') as z:
        for ix,(name,digest) in enumerate(CIFAR10.train_list):
            raw=z.read(MEMBER+name)
            if hashlib.md5(raw).hexdigest()!=digest:
                raise ValueError(name)
            data=pickle.loads(raw,encoding='bytes')[b'data'].reshape(10000,3,32,32).transpose(0,2,3,1)
            for begin in range(0,10000,2000):
                idx=10000*ix+begin
                path=out/f'train_{idx:05d}.npy'
                paths.append(path)
                if path.exists():
                    check(np.load(path),2000)
                    record(f'{idx+2000}/50000 reused {path.name}')
                    continue
                if model is None:
                    model,prep=model_for(info['device'])
                t=time.perf_counter()
                chunks=[]
                for k in range(begin,begin+2000,args.batch):
                    part=data[k:min(k+args.batch,begin+2000)]
                    x=torch.stack([prep(Image.fromarray(im)) for im in part])
                    feat=model.encode_image(x.to(info['device'])).float()
                    chunks.append(torch.nn.functional.normalize(feat,dim=-1).cpu().numpy())
                    if k==begin and not fresh:
                        record(f'First batch {len(x)} images in {time.perf_counter()-t:.2f}s')
                y=np.concatenate(chunks)
                check(y,2000)
                save(path,y)
                elapsed+=time.perf_counter()-t
                fresh+=len(y)
                record(f'{idx+2000}/50000 saved {path.name}, {fresh/elapsed:.2f} img/s, {elapsed:.1f}s encoding')
    features=np.concatenate([np.load(p) for p in paths])
    check(features,50000)
    save(out/'train.npy',features)
    info.update(batch=args.batch,split='CIFAR-10 train',order='data_batch_1..5, original row order',labels_used=False,
                shape=list(features.shape),new_images=fresh,new_encoding_seconds=elapsed,total_seconds=time.perf_counter()-start,
                feature_sha256=hashlib.sha256(features.tobytes()).hexdigest())
    (out/f"manifest_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(info,indent=2),encoding='utf8')
    record('Verified 50000 x 512 features and saved train.npy')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--batch',type=int,default=32)
    extract(p.parse_args())
