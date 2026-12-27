"""Local CLIP feature extraction. All persistent artifacts live below ROOT."""
import os, sys, time, platform, json, hashlib, pickle, zipfile, random
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
for key, folder in {"TEMP":".runtime/tmp","TMP":".runtime/tmp","TORCH_HOME":"cache/torch",
                    "MPLCONFIGDIR":"cache/matplotlib","PIP_CACHE_DIR":".runtime/pip"}.items():
    directory = ROOT / folder
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(directory)
sys.path.insert(0, str(ROOT / 'vendor'))
import torch, torchvision, clip, numpy as np, sklearn, psutil
from PIL import Image
from torchvision.datasets import CIFAR10

WEIGHT = ROOT / 'models/ViT-B-32.pt'
SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
MEMBER = 'CIFAR-10/cifar-10-batches-py/'

def dataset(n, seed):
    # Only unpickle the expected test batch, verified against torchvision's metadata.
    with zipfile.ZipFile(ROOT / 'data/CIFAR-10.zip') as z:
        name, digest = CIFAR10.test_list[0]
        raw = z.read(MEMBER + name)
        if hashlib.md5(raw).hexdigest() != digest:
            raise ValueError('CIFAR-10 test_batch checksum mismatch')
        d = pickle.loads(raw, encoding='bytes')
    x = d[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    y = np.array(d[b'labels'])
    # Simple random sampling without labels. All 10k retain original dataset order.
    ids = np.arange(len(y)) if n == len(y) else np.sort(np.random.default_rng(seed).choice(len(y), n, replace=False))
    return ids, x[ids], y[ids]

def setup(seed, threads, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return dict(started=datetime.now().astimezone().isoformat(timespec='seconds'),
                project=ROOT.name, python=platform.python_version(), os=platform.platform(),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                numpy=np.__version__, sklearn=sklearn.__version__, cpu=platform.processor(),
                cuda=torch.version.cuda, device=device, threads=threads, seed=seed,
                gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                model='OpenAI CLIP ViT-B/32', weights_sha256=SHA)

@torch.inference_mode()
def encode(images, ids, info, batch_size, refresh):
    with WEIGHT.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
            raise ValueError('Invalid ViT-B-32.pt')
    key = hashlib.sha256(ids.tobytes()+str((SHA,info['device'],info['torch'],info['torchvision'],batch_size,'v1')).encode()).hexdigest()[:16]
    path = ROOT/'cache'/f'clip_test_{len(ids)}_{key}.npy'
    info.update(batch_size=batch_size,cache=str(path.relative_to(ROOT)),cache_hit=path.is_file() and not refresh)
    if info['cache_hit']:
        print('Loading cached features:',path,flush=True)
        return np.load(path,allow_pickle=False)
    t=time.perf_counter()
    model, transform = clip.load(str(WEIGHT),device=info['device'],jit=False)
    model.eval()
    info['load_seconds']=round(time.perf_counter()-t,3)
    print('CLIP loaded in', info['load_seconds'],'s',flush=True)
    t=time.perf_counter()
    chunks=[]
    for i in range(0,len(images),batch_size):
        x = torch.stack([transform(Image.fromarray(im)) for im in images[i:i+batch_size]])
        feat = model.encode_image(x.to(info['device'])).float()
        chunks.append(torch.nn.functional.normalize(feat,dim=1).cpu().numpy())
        k = i + len(x)
        if i==0 or k==len(ids) or (i//batch_size+1)%5==0:
            print(f'{k}/{len(ids)}   {k/(time.perf_counter()-t):.2f} images/s',flush=True)
    features=np.concatenate(chunks)
    info['encoding_seconds']=round(time.perf_counter()-t,3)
    info['images_per_second']=round(len(ids)/info['encoding_seconds'],3)
    with path.with_suffix('.part').open('wb') as f:
        np.save(f,features)
    path.with_suffix('.part').replace(path)
    return features
