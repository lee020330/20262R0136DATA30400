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
a.eval_only=True
root=Path(__file__).resolve().parent; o=root/'outputs'; s=o/'multi_review_attention_v16'
save=o/'hybrid_ce_holdout_v77'; save.mkdir(exist_ok=True)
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
modelpath=o/'reviewwise_v25/best'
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


import time
import os

with np.load(o/'hybrid_holdout_v77/top100_preserve_holdout.npz') as z:
    new_ids=z['ids'].copy()
    new_mask=z['mask'].astype(bool)
    ix=z['indices'].copy()
    new_gold=z['gold'].copy()

assert np.array_equal(ix,hold)
assert np.array_equal(new_gold,vg[ix])
assert not np.intersect1d(ix,tune).size
assert ((new_ids[new_mask]>=0)&(new_ids[new_mask]<len(pids))).all()

with np.load(o/'reviewwise_v25/full_holdout.npz') as z:
    assert np.array_equal(z['ids'],ids)
    assert np.array_equal(z['mask'],mask)
    evaluated=z['evaluated']
    assert np.array_equal(z['gold'],vg[evaluated])
    assert np.isin(ix,evaluated).all()
    old_scores=z['scores'].copy()

assert np.isfinite(old_scores[ix][mask[ix]]).all()

with np.load(o/'reviewwise_score_v26/validation_results.npz') as z:
    assert np.array_equal(z['gold'],vg)
    baseline=z['predictions'][ix].copy()

cache_file=save/'scores_progress.npz'
scores=np.full(new_ids.shape,-np.inf,dtype=np.float32)

reuse=0
missing=0

for j,i in enumerate(ix):
    lookup={
        int(p):float(v)
        for p,v in zip(ids[i,mask[i]],old_scores[i,mask[i]])
    }

    valid=new_ids[j,new_mask[j]]
    assert len(np.unique(valid))==len(valid)

    for c in np.flatnonzero(new_mask[j]):
        p=int(new_ids[j,c])
        if p in lookup:
            scores[j,c]=lookup[p]
            reuse+=1
        else:
            missing+=1

print('CACHE REUSE',reuse,flush=True)
print('NEW CE REQUIRED',missing,flush=True)

if cache_file.exists():
    with np.load(cache_file) as z:
        assert np.array_equal(z['indices'],ix)
        assert np.array_equal(z['ids'],new_ids)
        assert np.array_equal(z['mask'],new_mask)
        assert np.array_equal(z['gold'],new_gold)

        previous=z['scores']
        assert previous.shape==scores.shape

        common=np.isfinite(scores)&np.isfinite(previous)
        assert np.array_equal(scores[common],previous[common])

        recovered=np.isfinite(previous)&new_mask
        scores[recovered]=previous[recovered]

    print('RESUMED CACHE',flush=True)

def checkpoint():
    temp=save/'scores_progress.tmp.npz'
    np.savez_compressed(
        temp,
        indices=ix,
        ids=new_ids,
        mask=new_mask,
        gold=new_gold,
        scores=scores
    )
    os.replace(temp,cache_file)

limit=min(a.eval_queries,len(ix))
assert limit>0
if a.smoke:
    limit=min(limit,8)

model.eval()
computed=0
start_time=time.time()

print('EVALUATION QUERIES',limit,flush=True)
print(
    'PENDING PAIRS',
    int((new_mask[:limit]&~np.isfinite(scores[:limit])).sum()),
    flush=True
)

try:
    with torch.inference_mode():
        for j in tqdm(range(limit),desc='V74 missing CE'):
            i=int(ix[j])
            rr=V[i]
            n=len(rr)

            pending=np.flatnonzero(
                new_mask[j]&~np.isfinite(scores[j])
            )

            chunk=max(1,32//n)

            for start in range(0,len(pending),chunk):
                jj=pending[start:start+chunk]
                cc=new_ids[j,jj]

                q=[r for _ in cc for r in rr]
                p=[P[int(c)] for c in cc for _ in rr]

                values=aggregate(
                    forward(q,p).reshape(len(cc),n)
                ).cpu().numpy()

                assert np.isfinite(values).all()

                scores[j,jj]=values
                computed+=len(jj)

            if (j+1)%25==0:
                checkpoint()

finally:
    checkpoint()

assert np.isfinite(scores[:limit][new_mask[:limit]]).all()

def rank_metrics(pred):
    return {
        f'R@{k}':float(
            (pred[:,:k]==new_gold[:limit,None]).any(1).mean()
        )
        for k in (1,5,10,20,50,100)
        if k<=pred.shape[1]
    }

old_order=np.argsort(
    -np.where(mask[ix[:limit]],old_scores[ix[:limit]],-np.inf),
    axis=1,
    kind='stable'
)

old_pred=np.take_along_axis(ids[ix[:limit]],old_order,axis=1)
old_valid=np.take_along_axis(mask[ix[:limit]],old_order,axis=1)
old_pred=np.where(old_valid,old_pred,-1)

new_order=np.argsort(
    -scores[:limit],
    axis=1,
    kind='stable'
)

new_pred=np.take_along_axis(new_ids[:limit],new_order,axis=1)
new_valid=np.take_along_axis(new_mask[:limit],new_order,axis=1)
new_pred=np.where(new_valid,new_pred,-1)

old_hit=(old_pred[:,:10]==new_gold[:limit,None]).any(1)
new_hit=(new_pred[:,:10]==new_gold[:limit,None]).any(1)
base_hit=(baseline[:limit]==new_gold[:limit,None]).any(1)

print('V25 OLD POOL',rank_metrics(old_pred),flush=True)
print('V26 BASELINE',float(base_hit.mean()),flush=True)
print('V74 NEW POOL',rank_metrics(new_pred),flush=True)

print(
    'V74 VS V25',
    'gain',int((new_hit&~old_hit).sum()),
    'loss',int((~new_hit&old_hit).sum()),
    flush=True
)

print(
    'V74 VS V26',
    'gain',int((new_hit&~base_hit).sum()),
    'loss',int((~new_hit&base_hit).sum()),
    flush=True
)

np.savez_compressed(
    save/f'results_{limit}.npz',
    indices=ix[:limit],
    ids=new_ids[:limit],
    mask=new_mask[:limit],
    gold=new_gold[:limit],
    scores=scores[:limit],
    predictions=new_pred[:,:10]
)

print('COMPUTED NEW PAIRS',computed,flush=True)
print('ELAPSED',round(time.time()-start_time,2),flush=True)
print('V77B FINISHED - FIXED HOLDOUT',flush=True)
