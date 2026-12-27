"""Prepare a compact distribution using official CIFAR-10 Python files and CLIP weights."""
from pathlib import Path
import hashlib, tarfile, zipfile, tempfile, argparse, urllib.request, shutil
ROOT=Path(__file__).resolve().parent
TMP=ROOT/'.runtime'/'tmp'
CIFAR=ROOT/'data'/'CIFAR-10.zip'
TGZ=ROOT/'data'/'cifar-10-python.tar.gz'
MODEL=ROOT/'models'/'ViT-B-32.pt'
SHA='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
MODEL_URL='https://openaipublic.blob.core.windows.net/clip/models/'+SHA+'/ViT-B-32.pt'
CIFAR_URL='https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
DIGESTS=['c99cafc152244af753f735de768cd75f','d4bba439e000b95fd0a9bffe97cbabec',
         '54ebc095f3ab1f0389bbae665268c751','634d18415352ddfa80567beed471001a',
         '482c414d41f54cd18b22e5b47cb7c3cb','40351d587109b95175f43aff81a1287e']
MEMBERS=dict(zip([f'data_batch_{i}' for i in range(1,6)]+['test_batch'], DIGESTS))
PREFIX='cifar-10-batches-py/'

def check(path,alg,want):
    with path.open('rb') as f:
        if hashlib.file_digest(f,alg).hexdigest()!=want:
            raise ValueError(f'Checksum mismatch: {path}. Inspect this file before trying again.')

def provide(path,url,alg,want,download):
    if path.is_file():
        check(path,alg,want)
        return
    if not download:
        raise FileNotFoundError(f'Put {url} in {path} or run with --download.')
    with tempfile.TemporaryDirectory(dir=TMP) as folder:
        dest=Path(folder)/path.name
        print('Fetching',url,flush=True)
        with urllib.request.urlopen(url,timeout=90) as src,dest.open('xb') as out:
            shutil.copyfileobj(src,out)
        check(dest,alg,want)
        dest.rename(path)

def verify(path):
    with zipfile.ZipFile(path) as z:
        for name,digest in MEMBERS.items():
            raw=z.read('CIFAR-10/'+PREFIX+name)
            if hashlib.md5(raw).hexdigest()!=digest: raise ValueError('Bad batch '+name)

def main(download):
    for p in (TMP,CIFAR.parent,MODEL.parent):p.mkdir(exist_ok=True,parents=True)
    if not CIFAR.is_file():
        provide(TGZ,CIFAR_URL,'md5','c58f30108f718f92721af3b95e74349a',download)
        with tempfile.TemporaryDirectory(dir=TMP) as folder:
            target=Path(folder)/CIFAR.name
            with tarfile.open(TGZ,'r:gz') as source, zipfile.ZipFile(target,'x') as z:
                for name in MEMBERS:
                    member=source.getmember(PREFIX+name)
                    if not member.isfile() or member.size>40000000: raise ValueError(name)
                    z.writestr('CIFAR-10/'+PREFIX+name,source.extractfile(member).read())
            verify(target)
            target.rename(CIFAR)
    verify(CIFAR)
    print('CIFAR-10 6 batches OK')
    provide(MODEL,MODEL_URL,'sha256',SHA,download)
    print('CLIP ViT-B/32 SHA-256 OK')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Fetch missing CIFAR-10 and ViT-B/32 files')
    main(parser.parse_args().download)
