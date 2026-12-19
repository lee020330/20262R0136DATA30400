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
import argparse,json,re,html,gc
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import vstack
ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
root=Path(__file__).resolve().parent; O=root/'outputs'; S=O/('tfidf_wordchar_v58_smoke' if a.smoke else 'tfidf_wordchar_v58'); S.mkdir(parents=True,exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def clean(x):
    if isinstance(x,list): return ' '.join(map(clean,x))
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>|\[\[VIDEOID:.*?\]\]',' ',html.unescape(str(x or '')))).strip()
rows=read(root/'data/train_gold.json'); cat={str(x['item_id']):x for x in read(root/'data/catalog.json')}; pids=list(map(str,read(O/'product_ids.json'))); mp={p:i for i,p in enumerate(pids)}; gold=np.array([mp[str(r['item_id'])] for r in rows]); va=np.array(read(O/'data_split.json')['val_indices'])
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    assert np.array_equal(gold[va],z['gold']); tune=z['tune_indices']; hold=z['holdout_indices']
assert not np.intersect1d(tune,hold).size
ix=va[tune[:32] if a.smoke else tune]; fields=['title','store','features','description']; docs=[' '.join(clean(cat[p].get(k)) for k in fields) for p in pids]; titles=[' '.join(clean(cat[p].get(k)) for k in fields[:2]) for p in pids]
reviews=[[clean(r.get('text')) for r in rows[i]['reviews']] for i in ix]; assert all(len(r)==5 for r in reviews)

# Compare the V51 word-only reference to a field-wise word/character kernel.
weights=(4,1,2,1); joint=[' '.join(r) for r in reviews]
# Store score matrices in disk-backed arrays, not large RAM allocations.
shape=(len(ix),len(pids)); paths=[]
for name,params in [('word',dict(ngram_range=(1,2),strip_accents='unicode')),('char',dict(analyzer='char_wb',ngram_range=(3,5),strip_accents='unicode'))]:
    v=TfidfVectorizer(**params,sublinear_tf=True,min_df=2,dtype=np.float32,max_features=400000)
    v.fit(docs); Q=v.transform(joint); path=S/(name+'_scores.npy'); paths.append(path)
    dest=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=shape); dest[:]=0
    for k,w in zip(fields,weights):
        print('INDEX',name,k,flush=True); m=v.transform([clean(cat[p].get(k)) for p in pids]).T.tocsr()
        for j in range(0,len(ix),16): dest[j:j+16]+=(Q[j:j+16]@m).toarray()*(w/sum(weights))
        del m; gc.collect()
    dest.flush(); del dest,Q,v; gc.collect()
word,char=[np.load(p,mmap_mode='r') for p in paths]
report=[]; best=-1
for alpha in (0,.1,.25,.4,.5,.75,1):
    preds=[]
    for j in range(0,len(ix),16):
        scores=(1-alpha)*word[j:j+16]+alpha*char[j:j+16]
        top=np.argsort(-scores,axis=1,kind='stable')[:,:100]; preds.append(top)
    pred=np.concatenate(preds); hits=pred==gold[ix,None]; r=dict(alpha=alpha,**{f'R{k}':float(hits[:,:k].any(1).mean()) for k in (1,10,50,100)}); report.append(r); print('V58',r,flush=True)
    if r['R10']>best:
        best=r['R10']; (S/'best.json').write_text(json.dumps(r,indent=2)); np.savez_compressed(S/'best_tune.npz',predictions=pred,indices=ix,gold=gold[ix])
(S/'results.json').write_text(json.dumps(report,indent=2)); print('V58 BEST',(S/'best.json').read_text(),flush=True)
