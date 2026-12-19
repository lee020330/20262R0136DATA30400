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
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ap=argparse.ArgumentParser()
ap.add_argument('--smoke',action='store_true')
ap.add_argument('--batch',type=int,default=16)
a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'
S=O/('query_length_v63_smoke' if a.smoke else 'query_length_v63'); S.mkdir(parents=True,exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
assert torch.cuda.is_available(), 'CUDA required'
assert read(O/'retriever_long_v56/best.json')['model']=='V56'
assert read(O/'retriever_fields_v53/results.json')['selected']=='long'
rows=read(root/'data/train_gold.json'); pids=read(O/'product_ids.json'); split=read(O/'data_split.json')
mp={str(p):i for i,p in enumerate(pids)}
gold=np.array([mp[str(r['item_id'])] for r in rows]); tr=np.array(split['train_indices']); va=np.array(split['val_indices'])
assert not np.intersect1d(gold[tr],gold[va]).size
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    assert np.array_equal(gold[va],z['gold']); tune=z['tune_indices']; hold=z['holdout_indices']
assert not np.intersect1d(tune,hold).size
ix=va[tune[:16] if a.smoke else tune]
P=F.normalize(torch.from_numpy(np.load(O/'retriever_fields_v53/best_product_embeddings.npy')).float().cuda(),dim=-1)
assert len(P)==len(pids)
tok=AutoTokenizer.from_pretrained(O/'supervised_retriever_rebuilt',local_files_only=True)
model=AutoModel.from_pretrained(O/'retriever_long_v56/best_query_encoder',local_files_only=True).cuda().eval()

def reviews(r):
    return [' '.join(str(x[k]) for k in ('title','summary','text','reviewText','review_text','body') if x.get(k)) for x in r['reviews']]

def prepare(r,mode,n):
    rr=reviews(r); joined=' '.join(rr)
    if mode!='balanced':
        return tok(joined[:3500] if mode=='baseline' else joined,truncation=True,max_length=n)
    parts=[tok.encode(t,add_special_tokens=False) for t in rr]
    budget=n-tok.num_special_tokens_to_add(pair=False)
    if not parts: return tok('',max_length=n,truncation=True)
    # Round-robin allocation redistributes unused budget from short reviews.
    sizes=[0]*len(parts)
    while budget:
        active=False
        for j,p in enumerate(parts):
            if sizes[j]<len(p) and budget:
                sizes[j]+=1; budget-=1; active=True
        if not active: break
    ids=[t for p,k in zip(parts,sizes) for t in p[:k]]
    return tok.prepare_for_model(ids,add_special_tokens=True,return_attention_mask=True,return_token_type_ids=True)

@torch.inference_mode()
def search(mode,n):
    out=[]
    for j in range(0,len(ix),a.batch):
        b=tok.pad([prepare(rows[int(i)],mode,n) for i in ix[j:j+a.batch]],padding=True,return_tensors='pt')
        b={k:v.cuda() for k,v in b.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            h=model(**b).last_hidden_state
        m=b['attention_mask'].unsqueeze(-1); q=F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
        out.append((q@P.T).topk(300,dim=1).indices.cpu().numpy())
    return np.concatenate(out)

def metrics(p):
    hits=p==gold[ix,None]
    return {f'R{k}':float(hits[:,:k].any(1).mean()) for k in (1,10,50,100,300)}

configs=[('baseline',320),('full',320),('full',384),('full',512),('balanced',320),('balanced',512)]
base=search(*configs[0]); bm=metrics(base); print('V56 BASE',bm,flush=True)
if not a.smoke:
    assert abs(bm['R10']-read(O/'retriever_long_v56/best.json')['R10'])<=.002,'Baseline reproduction failed'
    with np.load(O/'retriever_long_v56/best_tune.npz') as z:
        assert np.array_equal(z['indices'],ix) and np.array_equal(z['gold'],gold[ix])
        print('Baseline top100 row agreement',float((base[:,:100]==z['after'][:,:100]).all(1).mean()),flush=True)
bh=(base[:,:10]==gold[ix,None]).any(1); best=bm; chosen=configs[0]; pred=base; results=[]
for mode,n in configs[1:]:
    if n>model.config.max_position_embeddings: continue
    p=search(mode,n); m=metrics(p); hit=(p[:,:10]==gold[ix,None]).any(1)
    info=dict(mode=mode,length=n,**m,gain=int((hit&~bh).sum()),loss=int((bh&~hit).sum())); results.append(info); print('V63 TRIAL',info,flush=True)
    if m['R10']>best['R10'] and m['R100']>=bm['R100']-.005 and m['R300']>=bm['R300']-.005:
        chosen=(mode,n); best=m; pred=p
report=dict(baseline=bm,selected=dict(mode=chosen[0],length=chosen[1],**best),trials=results)
(S/'results.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(S/'predictions.npz',indices=ix,gold=gold[ix],before=base,after=pred)
print('V63 BEST',report['selected'],flush=True)
print('FINISHED; holdout not used; model and product embeddings unchanged',flush=True)
