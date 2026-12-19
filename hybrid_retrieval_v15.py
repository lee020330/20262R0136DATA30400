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

root = Path(__file__).resolve().parent
out = root / 'outputs'
save = out / 'hybrid_retrieval_v15'
save.mkdir(parents=True, exist_ok=True)
def load(p):
    return np.load(out / p, allow_pickle=False)
with load('ranking_loss_comparison_v1/shared_features.npz') as d:
    ids, mask, gold = d['val_ids'], d['val_mask'].astype(bool), d['val_gold']
with load('multi_objective_v5/validation_results.npz') as d:
    assert np.array_equal(gold, d['gold'])
    cat = d['score_catboost']
    tune, hold = d['tune_indices'], d['holdout_indices']
with load('multi_review_evidence_v6/validation_results.npz') as d:
    assert np.array_equal(gold, d['gold'])
    base = d['predictions']
new = load('supervised_retriever_rebuilt/val_top100.npy')
new_scores = load('supervised_retriever_rebuilt/val_top100_scores.npy')
assert new.shape == new_scores.shape == (len(gold), 100)
pids = json.loads((out/'product_ids.json').read_text(encoding='utf-8-sig'))
split = json.loads((out/'data_split.json').read_text(encoding='utf-8-sig'))
train = json.loads((root/'data/train_gold.json').read_text(encoding='utf-8-sig'))
pmap = {p:i for i,p in enumerate(pids)}
assert np.array_equal(gold, [pmap[train[i]['item_id']] for i in split['val_indices']])
assert np.all((new >= 0) & (new < len(pids)))
assert np.all((ids[mask] >= 0) & (ids[mask] < len(pids)))
assert np.all((base >= 0) & (base < len(pids)))
old_order = np.argsort(-np.where(mask, cat, -np.inf), axis=1)
old = [ids[i, old_order[i][mask[i, old_order[i]]]].tolist() for i in range(len(gold))]
def hits(rows):
    return np.array([int(g) in row for g,row in zip(gold,rows)])
def report(name,h):
    print(f'{name:28s} full={h.mean():.4f} tune={h[tune].mean():.4f} holdout={h[hold].mean():.4f}', flush=True)
old_h = hits(old)
new_h = hits(new)
report('V6 Top10', hits(base))
report('Old pool <=300', old_h)
report('New retriever Top10', hits(new[:,:10]))
report('New retriever Top100', new_h)
report('Old + new union', old_h | new_h)
print('Newly recovered:', int((new_h & ~old_h).sum()))
print('Still missing:', int((~(old_h | new_h)).sum()))
# Preserve V6 candidates; rank remaining items using reciprocal ranks.
def pool(weight, budget):
    result = []
    for b,o,n in zip(base,old,new):
        score = {}
        for r,p in enumerate(o,1):
            score[int(p)] = 1/(60+r)
        for r,p in enumerate(n,1):
            p=int(p)
            score[p] = score.get(p,0)+weight/(60+r)
        seen = set(map(int,b))
        row = list(dict.fromkeys(map(int,b)))
        row += [p for p in sorted(score,key=lambda p:(-score[p],p)) if p not in seen]
        result.append(row[:budget])
    return result
summary={}
for budget in (50,100,200,300):
    best = None
    for w in (.25,.5,1.,2.,4.):
        rows=pool(w,budget)
        h=hits(rows)
        if best is None or h[tune].mean()>best[0]:
            best=(h[tune].mean(),w,rows,h)
    _,w,rows,h=best
    report(f'Hybrid Top{budget} w={w}',h)
    arr=np.full((len(gold),budget),-1,dtype=np.int32)
    for i,row in enumerate(rows): arr[i,:len(row)]=row
    np.savez_compressed(save/f'pool_top{budget}.npz',ids=arr,mask=arr>=0,gold=gold,tune_indices=tune,holdout_indices=hold)
    summary[str(budget)]={'weight':w,'coverage':float(h.mean()),'holdout':float(h[hold].mean())}
(save/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('FINISHED:',save)
