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
import argparse, json, re, html, random
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

ap=argparse.ArgumentParser()
ap.add_argument('--smoke',action='store_true')
ap.add_argument('--epochs',type=int,default=3)
ap.add_argument('--batch',type=int,default=1,help='query groups per optimizer step')
ap.add_argument('--eval-queries',type=int,default=300)
ap.add_argument('--eval-only',action='store_true')
a=ap.parse_args()
root=Path(__file__).resolve().parent; o=root/'outputs'; s=o/'multi_review_attention_v16'
save=o/('reviewwise_v25_smoke' if a.smoke else 'reviewwise_v25'); save.mkdir(exist_ok=True)
assert torch.cuda.is_available(), 'CUDA required'
torch.manual_seed(42); rng=np.random.default_rng(42); random.seed(42)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def text(x):
    if isinstance(x,list): return ' '.join(map(text,x))
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>|\[\[VIDEOID:.*?\]\]',' ',html.unescape(str(x or '')))).strip()
rows=read(root/'data/train_gold.json'); cat={x['item_id']:x for x in read(root/'data/catalog.json')}; pids=read(o/'product_ids.json'); mp={p:i for i,p in enumerate(pids)}
ti=np.load(s/'train_indices.npy'); vi=np.load(s/'val_indices.npy'); g=np.load(s/'train_gold.npy'); vg=np.load(s/'val_gold.npy'); neg=np.load(o/'attention_ranker_v16/hard_negatives.npy')
assert len(ti)==18000 and len(vi)==2000 and not np.intersect1d(ti,vi).size
assert len(mp)==len(cat)==50000 and set(mp)==set(cat)
assert np.array_equal(g,[mp[rows[i]['item_id']] for i in ti]) and np.array_equal(vg,[mp[rows[i]['item_id']] for i in vi])
assert not np.intersect1d(g,vg).size and neg.shape==(len(ti),100) and ((neg>=0)&(neg<len(pids))).all() and not (neg==g[:,None]).any()
with np.load(o/'hybrid_retrieval_v15/pool_top100.npz') as z:
    ids=z['ids']; mask=z['mask'].astype(bool); tune=z['tune_indices']; hold=z['holdout_indices']; assert np.array_equal(vg,z['gold'])
with np.load(o/'multi_review_evidence_v6/validation_results.npz') as z:
    base=z['predictions']; assert np.array_equal(vg,z['gold'])
assert not np.intersect1d(tune,hold).size and ((ids[mask]>=0)&(ids[mask]<len(pids))).all()
lex={}; lp=o/'bert_hard_negative_v7/train_groups.jsonl'
if lp.exists():
    for line in lp.read_text(encoding='utf-8-sig').splitlines():
        r=json.loads(line); lex[r['query_id']]=[mp[p] for p in r['negative_ids'] if p in mp and p!=r['positive_id']]
modelpath=save/'best' if a.eval_only else root/'checkpoints/bert_finetuned/checkpoint_step_1000'
tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True)
model=AutoModelForSequenceClassification.from_pretrained(modelpath,num_labels=1,local_files_only=True).cuda()
if not a.eval_only: model.gradient_checkpointing_enable()
def revs(row):
    v=[text(r.get('text','')) for r in row['reviews'] if isinstance(r,dict)]; return [x for x in v if x][:5] or ['']
def enc(x,n): return tok.encode(x,add_special_tokens=False,truncation=True,max_length=n)
# Each review gets its own 160-token budget rather than splitting it five ways.
def qtokens(row): return [enc(r,160) for r in revs(row)]
def ptokens(pid):
    x=cat[pid]; title=enc(text(x.get('title')),64); rest=enc(' '.join(text(x.get(k)) for k in ('store','features','description')),125-len(title)); return title+[tok.sep_token_id]+rest
P=[ptokens(p) for p in tqdm(pids,desc='Product tokenization')]
V=[qtokens(rows[i]) for i in vi]; Q=[qtokens(rows[i]) for i in ti] if not a.eval_only else []
def forward(qs,ps):
    items=[]
    for q,p in zip(qs,ps):
        x=tok.build_inputs_with_special_tokens(q,p)
        items.append(dict(input_ids=x,attention_mask=[1]*len(x),token_type_ids=tok.create_token_type_ids_from_sequences(q,p)))
    b={k:v.cuda() for k,v in tok.pad(items,padding=True,return_tensors='pt').items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
        return model(**b).logits.float().flatten()
def aggregate(x): return .5*x.mean(-1)+.5*x.max(-1).values
@torch.inference_mode()
def evaluate(ix, tag):
    model.eval(); scores=np.full(ids.shape,-np.inf,np.float32)
    for i in tqdm(ix,desc=tag):
        pos=np.flatnonzero(mask[i]); rr=V[i]; n=len(rr)
        for start in range(0,len(pos),max(1,32//n)):
            jj=pos[start:start+max(1,32//n)]; cc=ids[i,jj]
            q=[r for _ in cc for r in rr]; p=[P[c] for c in cc for _ in rr]
            scores[i,jj]=aggregate(forward(q,p).reshape(len(cc),n)).cpu().numpy()
    order=np.argsort(-scores[ix],axis=1,kind='stable')[:,:10]; pred=np.take_along_axis(ids[ix],order,axis=1); valid=np.take_along_axis(mask[ix],order,axis=1); pred=np.where(valid,pred,-1)
    h=(pred==vg[ix,None]).any(1); b=(base[ix]==vg[ix,None]).any(1)
    print(tag,'baseline',b.mean(),'reviewwise',h.mean(),'gain',int((h&~b).sum()),'loss',int((~h&b).sum()),flush=True)
    np.savez_compressed(save/f'{tag}.npz',scores=scores,evaluated=ix,predictions=pred,gold=vg[ix],ids=ids,mask=mask)
    return h.mean()
if a.eval_only:
    evaluate(tune,'full_tune'); evaluate(hold,'full_holdout'); print('FINISHED'); raise SystemExit
opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01)
chosen=np.arange(len(ti)) if not a.smoke else np.arange(8)
steps=int(np.ceil(len(chosen)/a.batch))*(1 if a.smoke else a.epochs)
from transformers import get_linear_schedule_with_warmup
sched=get_linear_schedule_with_warmup(opt,max(1,int(.06*steps)),steps)
best=-1
for ep in range(1,1+(1 if a.smoke else a.epochs)):
    model.train(); losses=[]; order=rng.permutation(chosen)
    for start in tqdm(range(0,len(order),a.batch),desc=f'Epoch {ep}'):
        ii=order[start:start+a.batch]; qs=[]; ps=[]
        for i in ii:
            rr=Q[i]; rr=[rr[j] for j in rng.choice(len(rr),2,replace=len(rr)<2)]
            hard=list(dict.fromkeys(map(int,neg[i,:20]))); mid=list(dict.fromkeys(map(int,neg[i,20:])))
            candidates=[int(g[i])]+list(map(int,rng.choice(hard,2,replace=False)))
            sparse=[x for x in lex.get(rows[ti[i]]['query_id'],[]) if x not in candidates]
            pool=sparse or [x for x in mid if x not in candidates]; candidates.append(int(rng.choice(pool)))
            for c in candidates:
                qs.extend(rr); ps.extend([P[c]]*2)
        opt.zero_grad(set_to_none=True); logits=aggregate(forward(qs,ps).reshape(len(ii),4,2)); loss=F.cross_entropy(logits,torch.zeros(len(ii),dtype=torch.long,device='cuda'))
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step(); losses.append(loss.item())
    print('Epoch',ep,'loss',float(np.mean(losses)),flush=True)
    if a.smoke: evaluate(tune[:8],'smoke'); print('SMOKE FINISHED'); break
    score=evaluate(tune[:a.eval_queries],f'epoch_{ep}')
    if score>best:
        best=score; model.save_pretrained(save/'best'); tok.save_pretrained(save/'best'); print('Best saved',best,flush=True)
print('FINISHED')
