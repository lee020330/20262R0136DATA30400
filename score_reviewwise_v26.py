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
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import KFold

O=Path(__file__).resolve().parent/'outputs'
S=O/'reviewwise_v25'
OUT=O/'reviewwise_score_v26'; OUT.mkdir(exist_ok=True)
with np.load(O/'hybrid_retrieval_v15/pool_top100.npz') as z:
    ids=z['ids']; mask=z['mask'].astype(bool); gold=z['gold']; tune=z['tune_indices']; hold=z['holdout_indices']
with np.load(O/'multi_review_evidence_v6/validation_results.npz') as z:
    base=z['predictions']; assert np.array_equal(gold,z['gold'])
assert not np.intersect1d(tune,hold).size
scores=np.full(ids.shape,-np.inf,np.float32)
for name,ix in [('full_tune',tune),('full_holdout',hold)]:
    with np.load(S/f'{name}.npz') as z:
        assert np.array_equal(ids,z['ids']) and np.array_equal(mask,z['mask'])
        assert np.array_equal(ix,z['evaluated']) and np.array_equal(gold[ix],z['gold'])
        scores[ix]=z['scores'][ix]
assert np.isfinite(scores[mask]).all()
assert all(len(set(row[m]))==m.sum() for row,m in zip(ids,mask))
assert all(set(b).issubset(set(r[m])) for b,r,m in zip(base,ids,mask))

def pred(s):
    return np.take_along_axis(ids,np.argsort(-np.where(mask,s,-np.inf),axis=1,kind='stable')[:,:10],axis=1)
def hits(p): return (p==gold[:,None]).any(1)
bh=hits(base); ch=hits(pred(scores))
def report(name,p):
    h=hits(p)
    print(f'{name:26s} tune={h[tune].mean():.4f} holdout={h[hold].mean():.4f} full={h.mean():.4f} hold_gain={(h[hold]&~bh[hold]).sum()} hold_loss={(~h[hold]&bh[hold]).sum()}',flush=True)
report('V6',base); report('V25',pred(scores))
print('Top10 union oracle:',(bh|ch)[tune].mean(),(bh|ch)[hold].mean())

# Candidate features: no gold-derived values. All usable on future candidate pools.
F=np.zeros((*ids.shape,13),np.float32); rr=np.zeros(ids.shape,np.float32); br=np.zeros_like(rr)
for i in range(len(ids)):
    m=mask[i]; v=scores[i,m]; n=len(v); r=rankdata(-v,method='average'); p=np.flatnonzero(m)+1
    bmap={int(x):j+1 for j,x in enumerate(base[i])}; b=np.array([bmap.get(int(x),101) for x in ids[i,m]])
    sd=max(float(v.std()),1e-6); centered=(v-v.mean())/sd
    rr[i,m]=1/(10+r); br[i,m]=np.where(b<=10,1/(10+b),1/(10+p))
    F[i,m]=np.column_stack([v,centered,v-v.max(),r/n,1/(1+r),p/n,1/(1+p),b<=10,np.minimum(b,11),rr[i,m],br[i,m],np.full(n,sd),np.full(n,np.sort(v)[-1]-np.sort(v)[-2] if n>1 else 0)])
Y=(ids==gold[:,None])&mask

def fit(ix):
    m=mask[ix]; yy=Y[ix][m].astype(int)
    model=lgb.LGBMRanker(objective='lambdarank',metric='ndcg',lambdarank_truncation_level=15,n_estimators=150,learning_rate=.035,num_leaves=15,min_child_samples=100,reg_lambda=5,verbosity=-1,n_jobs=6,random_state=42)
    model.fit(F[ix][m],yy,group=m.sum(1)); return model

def apply(model,ix,out):
    m=mask[ix]; a=np.full(m.shape,-np.inf,np.float32); a[m]=model.predict(F[ix][m]); out[ix]=a

stack=np.full(ids.shape,-np.inf,np.float32)
for tr,va in KFold(5,shuffle=True,random_state=42).split(tune):
    apply(fit(tune[tr]),tune[va],stack)
model=fit(tune); apply(model,hold,stack)
model.booster_.save_model(str(OUT/'ranker.txt'))
stack_rr=np.zeros_like(rr)
for i,m in enumerate(mask): stack_rr[i,m]=1/(10+rankdata(-stack[i,m],method='average'))
# Select exclusively using tune predictions (stack scores are OOF on tune).
options=[('baseline',base)]
for name,signal in [('ce',rr),('stack',stack_rr)]:
    for w in (.1,.25,.5,.75,1.,2.,4.):
        options.append((f'{name}_{w}',pred(br+w*signal)))
options.append(('stack_only',pred(stack)))
for name,p in options: print(name,'tune',round(hits(p)[tune].mean(),4))
name,p=max(options,key=lambda x:hits(x[1])[tune].mean())
print('SELECTED',name); report('V26 FINAL',p)
np.savez_compressed(OUT/'validation_results.npz',predictions=p,gold=gold,ids=ids,mask=mask,stack_scores=stack,tune_indices=tune,holdout_indices=hold)
(OUT/'summary.json').write_text(json.dumps({'selected':name,'tune':float(hits(p)[tune].mean()),'holdout':float(hits(p)[hold].mean())},indent=2))
print('FINISHED')
