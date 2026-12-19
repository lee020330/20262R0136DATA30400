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
save=o/'review_logits_v79'; save.mkdir(exist_ok=True)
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


import os
import time

with np.load(o/'hybrid_retrieval_v73/top100_preserve_tune.npz') as z:
    new_ids = z['ids'].copy()
    new_mask = z['mask'].astype(bool)
    ix = z['indices'].copy()
    new_gold = z['gold'].copy()

assert np.array_equal(ix, tune)
assert np.array_equal(new_gold, vg[ix])
assert not np.intersect1d(ix, hold).size

with np.load(o/'hybrid_ce_v74/results_1000.npz') as z:
    assert np.array_equal(z['indices'], ix)
    assert np.array_equal(z['ids'], new_ids)
    assert np.array_equal(z['mask'], new_mask)
    assert np.array_equal(z['gold'], new_gold)
    reference = z['scores'].copy()

assert np.isfinite(reference[new_mask]).all()

nq, nc = new_ids.shape

review_counts = np.array(
    [len(V[int(i)]) for i in ix],
    dtype=np.int32
)

assert ((review_counts >= 1) & (review_counts <= 5)).all()

logits = np.full(
    (nq, nc, 5),
    np.nan,
    dtype=np.float32
)

done = np.zeros(nq, dtype=bool)

cache = save/'review_logits.npz'

if cache.exists():
    with np.load(cache) as z:
        assert np.array_equal(z['indices'], ix)
        assert np.array_equal(z['ids'], new_ids)
        assert np.array_equal(z['mask'], new_mask)
        assert np.array_equal(z['gold'], new_gold)
        assert np.array_equal(z['review_counts'], review_counts)

        logits = z['logits'].copy()
        done = z['done'].copy()

    print('RESUMED', int(done.sum()), flush=True)

def checkpoint():
    temp = save/'review_logits.tmp.npz'

    np.savez_compressed(
        temp,
        indices=ix,
        ids=new_ids,
        mask=new_mask,
        gold=new_gold,
        logits=logits,
        review_counts=review_counts,
        done=done
    )

    os.replace(temp, cache)

limit = min(a.eval_queries, nq)

if a.smoke:
    limit = min(limit, 8)

assert limit > 0

model.eval()
started = time.time()

pending = np.flatnonzero(~done[:limit])

print('TOTAL QUERIES', limit, flush=True)
print('PENDING QUERIES', len(pending), flush=True)

try:
    with torch.inference_mode():
        for j in tqdm(pending, desc='V79 review logits'):
            j = int(j)
            rr = V[int(ix[j])]
            n = len(rr)

            valid = np.flatnonzero(new_mask[j])

            chunk = max(1, 32//n)

            for start in range(0, len(valid), chunk):
                jj = valid[start:start+chunk]
                cc = new_ids[j,jj]

                q = [r for _ in cc for r in rr]
                p = [P[int(c)] for c in cc for _ in rr]

                values = forward(q,p).reshape(
                    len(cc),n
                ).cpu().numpy()

                assert np.isfinite(values).all()

                logits[j,jj,:n] = values

            assert np.isfinite(
                logits[j,valid,:n]
            ).all()

            done[j] = True

            if int(done.sum()) % 25 == 0:
                checkpoint()

finally:
    checkpoint()

assert done[:limit].all()

rebuilt = np.full(
    (limit,nc),
    -np.inf,
    dtype=np.float32
)

for j in range(limit):
    valid = new_mask[j]
    n = review_counts[j]

    v = logits[j,valid,:n]

    rebuilt[j,valid] = (
        .5*v.mean(1)+.5*v.max(1)
    )

m = new_mask[:limit]
error = np.abs(rebuilt[m]-reference[:limit][m])

def metrics(scores):
    order = np.argsort(
        -np.where(m,scores,-np.inf),
        axis=1,
        kind='stable'
    )

    pred = np.take_along_axis(
        new_ids[:limit],order,axis=1
    )

    valid = np.take_along_axis(m,order,axis=1)
    pred = np.where(valid,pred,-1)

    return {
        f'R{k}':float(
            (pred[:,:k]==new_gold[:limit,None]).any(1).mean()
        )
        for k in (1,5,10,20,50,100)
    }

print('REFERENCE',metrics(reference[:limit]))
print('REBUILT',metrics(rebuilt))
print('MEAN SCORE ERROR',float(error.mean()))
print('MAX SCORE ERROR',float(error.max()))
print('P95 SCORE ERROR',float(np.percentile(error,95)))
print('COMPLETED',int(done.sum()))
print('ELAPSED',round(time.time()-started,2))
print('V79A FINISHED - TUNE ONLY')
