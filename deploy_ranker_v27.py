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
import argparse, json, re, html, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from scipy.stats import rankdata
import lightgbm as lgb
from tqdm import tqdm

ap=argparse.ArgumentParser(); ap.add_argument('--test',action='store_true'); ap.add_argument('--batch',type=int,default=32); a=ap.parse_args()
R=Path(__file__).resolve().parent; O=R/'outputs'; S=O/'deploy_v27'; S.mkdir(exist_ok=True)
D=O/'supervised_retriever_rebuilt'; C=O/'reviewwise_v25'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
pids=read(O/'product_ids.json'); mp={p:i for i,p in enumerate(pids)}; cat={p['item_id']:p for p in read(R/'data/catalog.json')}; assert len(mp)==len(cat)==50000 and set(mp)==set(cat)
train=read(R/'data/train_gold.json'); vi=read(O/'data_split.json')['val_indices']; val=[train[i] for i in vi]; gold=np.array([mp[r['item_id']] for r in val]); rows=read(R/'data/test_queries.json') if a.test else val
with np.load(O/'hybrid_retrieval_v15/pool_top100.npz') as z:
    oldids=z['ids']; oldmask=z['mask'].astype(bool); tune=z['tune_indices']; hold=z['holdout_indices']; assert np.array_equal(gold,z['gold'])
assert torch.cuda.is_available()
def text(x):
    if isinstance(x,list): return ' '.join(map(text,x))
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>|\[\[VIDEOID:.*?\]\]',' ',html.unescape(str(x or '')))).strip()
def revs(r): return [x for x in [text(t.get('text','')) for t in r['reviews'] if isinstance(t,dict)] if x][:5] or ['']
def rawtext(v):
    if isinstance(v,list): return ' '.join(map(rawtext,v))
    if isinstance(v,dict): return ' '.join(map(rawtext,v.values()))
    return '' if v is None else str(v)
def densequery(r):
    def review(t):
        if not isinstance(t,dict): return rawtext(t)
        parts=[rawtext(t[k]) for k in ('title','summary','text','reviewText','review_text','body') if t.get(k)]
        return ' '.join(parts) if parts else rawtext(t)
    return ' '.join(review(t) for t in r['reviews'])[:3500]
mode='test' if a.test else 'val'; poolfile=S/f'{mode}_pool.npz'
if poolfile.exists():
    with np.load(poolfile) as z:
        ids=z['ids']; feats=z['features']; assert np.array_equal(z['query_ids'],[r['query_id'] for r in rows])
else:
    print('Building identical validation/test candidate generator',flush=True)
    P=np.load(D/'product_embeddings.npy').astype(np.float32); assert P.shape[0]==len(pids)
    if a.test:
        tok=AutoTokenizer.from_pretrained(D,local_files_only=True); model=AutoModel.from_pretrained(D,local_files_only=True).cuda().eval(); qv=[]
        with torch.inference_mode():
            for start in tqdm(range(0,len(rows),64),desc='Dense query embeddings'):
                b=tok([densequery(r) for r in rows[start:start+64]],padding=True,truncation=True,max_length=320,return_tensors='pt').to('cuda')
                h=model(**b).last_hidden_state.float(); m=b.attention_mask.unsqueeze(-1); qv.append(F.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),dim=-1).cpu().numpy())
        Q=np.concatenate(qv); del model,tok; torch.cuda.empty_cache()
    else: Q=np.load(D/'val_query_embeddings.npy').astype(np.float32)
    assert Q.shape==(len(rows),P.shape[1]); pt=torch.from_numpy(P).cuda()
    documents=[' '.join(text(cat[p].get(k)) for k in ('title','title','store','features','description')) for p in pids]
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,sublinear_tf=True,stop_words='english',dtype=np.float32)
    X=vec.fit_transform(documents); ids=np.empty((len(rows),100),np.int32); feats=np.empty((len(rows),100,5),np.float32)
    for start in tqdm(range(0,len(rows),32),desc='Hybrid candidates'):
        end=min(start+32,len(rows)); ds=(torch.from_numpy(Q[start:end]).cuda()@pt.T).cpu().numpy(); ls=(vec.transform([' '.join(revs(r)) for r in rows[start:end]])@X.T).toarray()
        for j,(d,l) in enumerate(zip(ds,ls)):
            dr=np.argpartition(-d,199)[:200]; dr=dr[np.argsort(-d[dr])]; lr=np.argpartition(-l,199)[:200]; lr=lr[np.argsort(-l[lr])]
            dm={int(x):i+1 for i,x in enumerate(dr)}; lm={int(x):i+1 for i,x in enumerate(lr)}
            def rr(x): return (1/(60+dm[x]) if x in dm else 0)+(.5/(60+lm[x]) if x in lm else 0)
            chosen=sorted(set(dm)|set(lm),key=lambda x:(-rr(x),x))[:100]; ids[start+j]=chosen; feats[start+j]=[[d[x],l[x],dm.get(x,201),lm.get(x,201),rr(x)] for x in chosen]
    del pt; torch.cuda.empty_cache(); np.savez_compressed(poolfile,ids=ids,features=feats,query_ids=np.array([r['query_id'] for r in rows]))
assert ids.shape==(len(rows),100) and feats.shape==(len(rows),100,5)
cache=S/f'{mode}_ce.npy'
if cache.exists(): scores=np.load(cache); assert scores.shape==ids.shape
else:
    scores=np.full(ids.shape,np.nan,np.float32)
    if not a.test:
        for tag,ix in [('full_tune',tune),('full_holdout',hold)]:
            with np.load(C/f'{tag}.npz') as z:
                assert np.array_equal(z['ids'],oldids) and np.array_equal(z['mask'],oldmask) and np.array_equal(z['evaluated'],ix)
                for i in ix:
                    m={int(p):float(s) for p,s in zip(oldids[i,oldmask[i]],z['scores'][i,oldmask[i]])}; scores[i]=[m.get(int(p),np.nan) for p in ids[i]]
    np.save(cache,scores)
print('Cached CE pairs:',np.isfinite(scores).sum(),'/',scores.size,flush=True)
if not np.isfinite(scores).all():
    tok=AutoTokenizer.from_pretrained(C/'best',local_files_only=True); model=AutoModelForSequenceClassification.from_pretrained(C/'best',local_files_only=True).cuda().eval()
    def enc(x,n): return tok.encode(x,add_special_tokens=False,truncation=True,max_length=n)
    def product(p):
        x=cat[p]; title=enc(text(x.get('title')),64); return title+[tok.sep_token_id]+enc(' '.join(text(x.get(k)) for k in ('store','features','description')),125-len(title))
    P=[product(p) for p in tqdm(pids,desc='Product tokens')]
    with torch.inference_mode():
        for i in tqdm(range(len(rows)),desc='Missing CE scores'):
            missing=np.flatnonzero(~np.isfinite(scores[i])); rr=[enc(r,160) for r in revs(rows[i])]; n=len(rr)
            for start in range(0,len(missing),max(1,a.batch//n)):
                jj=missing[start:start+max(1,a.batch//n)]; items=[]
                for c in ids[i,jj]:
                    for q in rr:
                        p=P[c]; x=tok.build_inputs_with_special_tokens(q,p); items.append(dict(input_ids=x,attention_mask=[1]*len(x),token_type_ids=tok.create_token_type_ids_from_sequences(q,p)))
                b=tok.pad(items,padding=True,return_tensors='pt').to('cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): v=model(**b).logits.float().reshape(len(jj),n)
                scores[i,jj]=(.5*v.mean(-1)+.5*v.max(-1).values).cpu().numpy()
            if (i+1)%100==0: np.save(cache,scores)
    np.save(cache,scores); del model; torch.cuda.empty_cache()
assert np.isfinite(scores).all()
rank=np.array([rankdata(-s) for s in scores]); pos=np.broadcast_to(np.arange(1,101),ids.shape); sd=np.maximum(scores.std(1,keepdims=True),1e-6)
X=np.concatenate([feats,scores[:,:,None],((scores-scores.mean(1,keepdims=True))/sd)[:,:,None],rank[:,:,None],pos[:,:,None],(scores-scores.max(1,keepdims=True))[:,:,None]],axis=-1).astype(np.float32)
def pred(s): return np.take_along_axis(ids,np.argsort(-s,axis=1,kind='stable')[:,:10],axis=1)
rr=1/(10+rank); base=1/(10+pos)
if not a.test:
    Y=(ids==gold[:,None]).astype(int); print('Pool recall:',Y.any(1).mean())
    def fit(ix):
        m=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,num_leaves=15,learning_rate=.035,min_child_samples=100,reg_lambda=5,verbosity=-1,n_jobs=6,random_state=42); m.fit(X[ix].reshape(-1,X.shape[-1]),Y[ix].ravel(),group=[100]*len(ix)); return m
    stack=np.zeros(ids.shape,np.float32)
    for tr,va in KFold(5,shuffle=True,random_state=42).split(tune): stack[tune[va]]=fit(tune[tr]).predict(X[tune[va]].reshape(-1,X.shape[-1])).reshape(-1,100)
    m=fit(tune); stack[hold]=m.predict(X[hold].reshape(-1,X.shape[-1])).reshape(-1,100); m.booster_.save_model(str(S/'ranker.txt'))
else:
    m=lgb.Booster(model_file=str(S/'ranker.txt')); stack=m.predict(X.reshape(-1,X.shape[-1])).reshape(-1,100)
sr=1/(10+np.array([rankdata(-s) for s in stack])); options={'retrieval':base,'ce':rr,'stack':sr}
for name,signal in [('ce',rr),('stack',sr)]:
    for w in (.25,.5,1,2,4): options[f'{name}_{w}']=base+w*signal
if not a.test:
    def hit(s): return (pred(s)==gold[:,None]).any(1)
    for name,s in options.items(): print(name,'tune',round(hit(s)[tune].mean(),4))
    selected=max(options,key=lambda k:hit(options[k])[tune].mean()); h=hit(options[selected]); print('V27 FINAL',selected,'tune',h[tune].mean(),'holdout',h[hold].mean(),'full',h.mean()); (S/'config.json').write_text(json.dumps({'selected':selected})); np.savez_compressed(S/'validation_results.npz',predictions=pred(options[selected]),gold=gold)
else:
    selected=read(S/'config.json')['selected']; prediction=pred(options[selected]); assert len(rows)==19858 and len({r['query_id'] for r in rows})==len(rows); assert all(len(set(r))==10 for r in prediction)
    with (S/'submission.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['query_id']+[f'item_id_{i}' for i in range(1,11)]); w.writerows([[r['query_id']]+[pids[i] for i in p] for r,p in zip(rows,prediction)])
    print('Saved',S/'submission.csv')
print('FINISHED')
