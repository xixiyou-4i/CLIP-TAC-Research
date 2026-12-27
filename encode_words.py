"""Encode the TAC WordNet CSV. Encode identical strings once, restore original rows."""
import argparse, sys, hashlib, time, json, csv
from datetime import datetime
sys.dont_write_bytecode=True
from encode_train import model_for,save,check
from src.core import ROOT,setup,clip,np,torch,SHA

PROMPTS=['a photo of the {}.', 'itap of a {}.', 'a bad photo of the {}.', 'a origami {}.',
         'a photo of the large {}.', 'a {} in a video game.', 'art of the {}.']
VOCAB=ROOT/'data/WordNetNouns.csv'
def words():
    with VOCAB.open(encoding='utf-8-sig',newline='') as f:
        return [r['word'] for r in csv.DictReader(f)]
def text_folder(info,prompts):
    digest=hashlib.sha256(VOCAB.read_bytes()).hexdigest()[:12]
    return ROOT/'cache'/f"text_{info['device']}_{digest}_{SHA[:12]}_p{prompts}_v1"

def trimmed(m,tokens):
    # The causal mask prevents end-of-text (EOT) attending to padding. Slice only after the last EOT.
    last=tokens.argmax(-1)
    n=int(last.max())+1
    x=m.token_embedding(tokens[:,:n]).to(m.dtype)+m.positional_embedding[:n].to(m.dtype)
    blocks=m.transformer.resblocks
    masks=[b.attn_mask for b in blocks]
    try:
        for b,mask in zip(blocks,masks):
            b.attn_mask=mask[:n,:n]
        x=m.transformer(x.permute(1,0,2)).permute(1,0,2)
    finally:
        for b,mask in zip(blocks,masks):
            b.attn_mask=mask
    x=m.ln_final(x).to(m.dtype)
    return x[torch.arange(len(tokens),device=x.device),last]@m.text_projection

@torch.inference_mode()
def encode_text(args):
    info=setup(42,args.threads,args.device)
    out=text_folder(info,args.prompts)
    out.mkdir(exist_ok=True,parents=True)
    def log(s):
        msg=f'{datetime.now().isoformat(timespec="seconds")}  {s}'
        print(msg,flush=True)
        with (out/'process.log').open('a',encoding='utf8') as f: print(msg,file=f)
    rows=words()
    unique=list(dict.fromkeys(rows))
    lookup={w:i for i,w in enumerate(unique)}
    back=np.array([lookup[w] for w in rows])
    m,_=model_for(info['device'])
    sample=clip.tokenize([PROMPTS[0].format(w) for w in unique[::4577]],truncate=True).to(info['device'])
    full=m.encode_text(sample).float()
    short=trimmed(m,sample).float()
    similarity=torch.nn.functional.cosine_similarity(full,short,dim=1).min().item()
    if not similarity>0.99998: raise ValueError('Encoding parity test failed')
    log(f'WordNet {len(rows)} rows, {len(unique)} unique nouns, min cosine vs CLIP = {similarity:.9f}')
    info.update(rows=len(rows),unique=len(unique),templates=PROMPTS[:args.prompts],batch=args.batch,
                input_sha256=hashlib.sha256(VOCAB.read_bytes()).hexdigest(),min_cosine=similarity)
    t=time.perf_counter()
    new=0
    blocks=[]
    for a in range(0,len(unique),4096):
        w=unique[a:a+4096]
        file=out/f'words_{a:06d}.npy'
        blocks.append(file)
        if file.exists():
            check(np.load(file),len(w))
            log(f'Reuse {file.name}')
            continue
        sums=np.zeros((len(w),512),dtype=np.float32)
        for template in PROMPTS[:args.prompts]:
            tok=clip.tokenize([template.format(word) for word in w],truncate=True)
            order=tok.argmax(dim=1).argsort()
            for idx in order.split(args.batch):
                feats=trimmed(m,tok[idx].to(info['device'])).float().cpu().numpy()
                sums[idx.numpy()]+=feats
        encoded=sums/np.linalg.norm(sums,axis=1,keepdims=True)
        check(encoded,len(w))
        save(file,encoded)
        new+=len(w)
        log(f'{a+len(w)}/{len(unique)} unique nouns, {new/(time.perf_counter()-t):.1f} nouns/s')
    feat=np.concatenate([np.load(file) for file in blocks])[back]
    check(feat,len(rows))
    save(out/'wordnet.npy',feat)
    info.update(new_unique=new,seconds=time.perf_counter()-t,feature_sha256=hashlib.sha256(feat.tobytes()).hexdigest())
    (out/f'manifest_{datetime.now():%Y%m%d_%H%M%S}.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    log(f'Verified {len(rows)} x 512 feature matrix')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prompts',type=int,choices=[1,7],default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    encode_text(p.parse_args())
