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
import argparse, json, re, html
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from scipy.stats import rankdata

ap=argparse.ArgumentParser()
ap.add_argument('--queries-per-split',type=int,default=300)
ap.add_argument('--batch',type=int,default=32)
a=ap.parse_args()
R=Path(__file__).resolve().parent; O=R/'outputs'; S=O/'late_interaction_v18'; S.mkdir(exist_ok=True)
assert torch.cuda.is_available(), 'CUDA required'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
rows=read(R/'data/train_gold.json'); catalog=read(R/'data/catalog.json'); pids=read(O/'product_ids.json'); split=read(O/'data_split.json')
by={p['item_id']:p for p in catalog}; assert len(by)==len(pids)==50000 and set(by)==set(pids)
lookup={p:i for i,p in enumerate(pids)}
with np.load(O/'hybrid_retrieval_v15/pool_top100.npz',allow_pickle=False) as d:
    ids=d['ids']; mask=d['mask'].astype(bool); gold=d['gold']; tune=d['tune_indices']; hold=d['holdout_indices']
with np.load(O/'multi_review_evidence_v6/validation_results.npz',allow_pickle=False) as d:
    base=d['predictions']; assert np.array_equal(gold,d['gold'])
assert np.array_equal(gold,[lookup[rows[i]['item_id']] for i in split['val_indices']])
assert not np.intersect1d(tune,hold).size
assert a.queries_per_split>0 and a.batch>0
T=tune[:a.queries_per_split]; H=hold[:a.queries_per_split]; Q=np.concatenate([T,H]); assert len(T) and len(H)
assert np.all((ids[mask]>=0)&(ids[mask]<len(pids)))
assert all(set(base[i]).issubset(set(ids[i,mask[i]])) for i in Q)
model_path=O/'supervised_retriever_rebuilt'
tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True); model=AutoModel.from_pretrained(model_path,local_files_only=True).cuda().eval()
def text(v):
    if isinstance(v,list): return ' '.join(text(x) for x in v)
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',html.unescape(str(v or '')))).strip()
products=[' '.join(text(by[p].get(k,'')) for k in ('title','store','features','description')) for p in pids]
@torch.inference_mode()
def encode(texts,length):
    inp=tok(texts,padding=True,truncation=True,max_length=length,return_special_tokens_mask=True,return_tensors='pt')
    valid=(inp['attention_mask'].bool() & ~inp.pop('special_tokens_mask').bool()).cuda()
    inp={k:v.cuda() for k,v in inp.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**inp).last_hidden_state
    return F.normalize(h.float(),dim=-1),valid
scores=np.full((len(gold),ids.shape[1],2),np.nan,np.float32)
for step,i in enumerate(Q,1):
    rr=rows[split['val_indices'][int(i)]]['reviews']; reviews=[text(r.get('text','')) for r in rr if isinstance(r,dict) and r.get('text')]; reviews=[r for r in reviews if r][:5] or ['product']
    qe,qm=encode(reviews,160); qtokens=qe[qm]; lengths=qm.sum(1).tolist(); pos=np.flatnonzero(mask[i]); assert len(qtokens)>0
    for start in range(0,len(pos),a.batch):
        ix=pos[start:start+a.batch]; pe,pm=encode([products[j] for j in ids[i,ix]],192)
        sim=torch.einsum('qd,bpd->bqp',qtokens,pe).masked_fill(~pm[:,None,:],-1.0).amax(-1)
        means=[]; off=0
        for n in lengths:
            if n: means.append(sim[:,off:off+n].mean(1))
            off+=n
        m=torch.stack(means,1); scores[i,ix,0]=m.mean(1).cpu().numpy(); scores[i,ix,1]=m.max(1).values.cpu().numpy()
    if step%25==0 or step==len(Q): print(f'Inference {step}/{len(Q)}',flush=True)
np.savez_compressed(S/f'scores_{len(Q)}.npz',scores=scores,ids=ids,gold=gold,indices=Q)
def hit(pred,idx): return np.any(pred[idx]==gold[idx,None],axis=1).mean()
def report(name,pred): print(f'{name:26s} tune={hit(pred,T):.4f} holdout={hit(pred,H):.4f}',flush=True)
report('V6',base)
best=base.copy(); best_t=hit(base,T); config={'budget':0}
for k,name in enumerate(['review_mean','review_max']):
    standalone=base.copy(); alternatives={}
    for i in Q:
        ix=np.flatnonzero(mask[i]); raw=scores[i,ix,k]; order=np.argsort(-raw,kind='stable'); standalone[i]=ids[i,ix[order[:10]]]
        rank=rankdata(raw)/len(raw); prior=1-np.arange(len(ix))/len(ix)
        for w in [0.25,0.5,0.75,1.0]:
            s=w*rank+(1-w)*prior; ordered=ids[i,ix[np.argsort(-s,kind='stable')]]; alternatives[i,w]=[int(x) for x in ordered if x not in base[i]]
    report(name,standalone)
    for w in [0.25,0.5,0.75,1.0]:
        for budget in [1,2,3,4]:
            pred=base.copy()
            for i in Q:
                add=alternatives[i,w][:budget]; n=len(add)
                if n: pred[i,-n:]=add
            t=hit(pred,T)
            if t>best_t: best_t=t; best=pred; config={'pooling':name,'weight':w,'budget':budget}
print('Selected on tune:',config); report('V18 FINAL',best)
bh=np.any(base[H]==gold[H,None],axis=1); nh=np.any(best[H]==gold[H,None],axis=1)
print('Holdout gain:',int((nh&~bh).sum()),'loss:',int((bh&~nh).sum()))
np.savez_compressed(S/f'predictions_{len(Q)}.npz',predictions=best[Q],gold=gold[Q],indices=Q)
(S/f'summary_{len(Q)}.json').write_text(json.dumps({'config':config,'v6_tune':float(hit(base,T)),'v6_holdout':float(hit(base,H)),'v18_tune':float(hit(best,T)),'v18_holdout':float(hit(best,H))},indent=2))
print('FINISHED')
