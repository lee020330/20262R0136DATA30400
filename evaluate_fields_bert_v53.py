# --- reproducibility: fixed random seeds (header added for the submission; rest of the file unchanged) ---
import random as _seed_random
import numpy as _seed_numpy
_seed_random.seed(42)
_seed_numpy.random.seed(42)
try:
    import torch as _seed_torch
    _seed_torch.manual_seed(42)
    _seed_torch.cuda.manual_seed_all(42)
except ImportError:
    pass
# -----------------------------------------------------------------------------
import argparse, csv, json, gc, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ap=argparse.ArgumentParser()
ap.add_argument('--smoke',action='store_true')
ap.add_argument('--extended',action='store_true')
a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'; D=O/'supervised_retriever_rebuilt'; INIT=O/'retriever_sweep_v39/best_query_encoder'
S=O/('retriever_fields_v53_smoke' if a.smoke else 'retriever_fields_v53'); S.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
rows=read(root/'data/train_gold.json'); pids=read(O/'product_ids.json'); split=read(O/'data_split.json')
mp={str(p):i for i,p in enumerate(pids)}; gold=np.array([mp[str(r['item_id'])] for r in rows]); tr=np.array(split['train_indices']); va=np.array(split['val_indices'])
assert not np.intersect1d(gold[tr],gold[va]).size
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    assert np.array_equal(gold[va],z['gold']); tune=z['tune_indices']; hold=z['holdout_indices']
assert not np.intersect1d(tune,hold).size
vt=va[tune[:16] if a.smoke else tune]
P=F.normalize(torch.from_numpy(np.load(D/'product_embeddings.npy')).float().cuda(),dim=-1); assert len(P)==len(pids)
tok=AutoTokenizer.from_pretrained(D,local_files_only=True)
def fresh():
    torch.manual_seed(42); return AutoModel.from_pretrained(INIT,local_files_only=True).cuda()
def text(r): return ' '.join(' '.join(str(x[k]) for k in ('title','summary','text','reviewText','review_text','body') if x.get(k)) for x in r['reviews'])[:3500]
def enc(model,ix,review=None):
    t=tok([(text(rows[int(i)]) if review is None else str(rows[int(i)]['reviews'][review].get('text',''))) for i in ix],padding=True,truncation=True,max_length=320 if review is None else 128,return_tensors='pt'); t={k:v.cuda() for k,v in t.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**t).last_hidden_state
    m=t['attention_mask'].unsqueeze(-1); return F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
@torch.no_grad()
def search(model,ix,bs=32,anchors=False):
    model.eval(); out=[]; emb=[]
    for i in range(0,len(ix),bs):
        q=enc(model,ix[i:i+bs]); out.append((q@P.T).topk(300,dim=1).indices.cpu().numpy())
        if anchors: emb.append(q.cpu().numpy())
    return np.concatenate(out), np.concatenate(emb) if anchors else None
def metrics(pred,ix):
    hits=pred==gold[ix,None]; return {f'R{k}':float(hits[:,:k].any(1).mean()) for k in (1,10,50,100,300)}
def textify(v):
    if v is None: return ''
    if isinstance(v,list): return ' '.join(map(textify,v))
    if isinstance(v,dict): return ' '.join(map(textify,v.values()))
    return str(v)
cat={str(x['item_id']):x for x in read(root/'data/catalog.json')}
assert set(cat)==set(map(str,pids))

from tqdm.auto import tqdm
@torch.inference_mode()
def embed(model,texts,maxlen,bs=64):
    model.eval(); out=[]
    for j in tqdm(range(0,len(texts),bs),desc='Encode'):
        t=tok(texts[j:j+bs],padding=True,truncation=True,max_length=maxlen,return_tensors='pt'); t={k:v.cuda() for k,v in t.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**t).last_hidden_state
        m=t['attention_mask'].unsqueeze(-1); out.append(F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1).cpu())
    return torch.cat(out)
qmodel=fresh(); base,qe=search(qmodel,vt,16,True); del qmodel
print('V39 BASE',metrics(base,vt),flush=True)
qm=torch.from_numpy(qe).cuda(); pm=AutoModel.from_pretrained(D,local_files_only=True).cuda()
fields=[[textify(cat[str(pid)].get(k,'')) for pid in pids] for k in ('title','store','features','description')]
T,U,Ft,De=fields
configs=[('original',192,[t+'. '+u+'. '+f[:600]+'. '+d[:500] for t,u,f,d in zip(*fields)]),('long',320,[t+'. '+u+'. '+f+'. '+d for t,u,f,d in zip(*fields)]),('title_repeat',192,[t+'. '+t+'. '+u+'. '+f[:600]+'. '+d[:500] for t,u,f,d in zip(*fields)]),('title_features',192,[t+'. '+u+'. '+f for t,u,f,d in zip(*fields)]),('features_first',256,[t+'. '+f+'. '+u+'. '+d for t,u,f,d in zip(*fields)])]
if a.smoke: configs=configs[:1]
best=metrics(base,vt)['R10']; selected='V39'; report=[]
for name,length,docs in configs:
    pp=embed(pm,docs,length,32).cuda(); pred=np.concatenate([(q@pp.T).topk(300,dim=1).indices.cpu().numpy() for q in qm.split(32)])
    m=metrics(pred,vt); r=dict(model=name,length=length,**m); report.append(r); print('FIELD',r,flush=True)
    if name=='original': print('BASELINE TOP100 AGREEMENT',float((pred[:,:100]==base[:,:100]).all(1).mean()),flush=True)
    if m['R10']>best:
        best=m['R10']; selected=name; np.savez_compressed(S/'best_tune.npz',predictions=pred,indices=vt,gold=gold[vt]); np.save(S/'best_product_embeddings.npy',pp.cpu().numpy())
    del pp
(S/'results.json').write_text(json.dumps(dict(selected=selected,R10=best,trials=report),indent=2)); print('V53 BEST',selected,best,flush=True)
