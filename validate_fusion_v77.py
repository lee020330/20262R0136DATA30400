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
from itertools import product
import numpy as np

O = Path("outputs")
S = O / "ranking_holdout_v77"
S.mkdir(exist_ok=True)

with np.load(O/"hybrid_ce_holdout_v77/results_1000.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    ce = z["scores"].copy()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    tune = z["tune_indices"]
    hold = z["holdout_indices"]
    assert np.array_equal(ix, hold)
    assert np.array_equal(gold, z["gold"][ix])

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

assert not np.intersect1d(ix, tune).size
assert np.isfinite(ce[mask]).all()

with np.load(O/"reviewwise_score_v26/validation_results.npz") as z:
    base = z["predictions"][ix].copy()
    assert np.array_equal(gold, z["gold"][ix])

def aligned(path, key):
    with np.load(O/path) as z:
        indices = z["indices"]
        assert len(np.unique(indices)) == len(indices)
        lookup = {
            int(v): j for j,v in enumerate(indices)
        }
        order = [lookup[int(v)] for v in vi[ix]]
        assert np.array_equal(z["gold"][order], gold)
        return z[key][order].copy()

bert = aligned(
    "dual_holdout_v71/20261127231946216912/predictions.npz",
    "V71"
)

bert66 = aligned(
    "balanced_holdout_v66/20261127231121179859/predictions.npz",
    "V66"
)

tfidf = aligned(
    "tfidf_v58_holdout/fixed_holdout.npz",
    "predictions"
)

with np.load(O/"hybrid_holdout_v77/top100_free_holdout.npz") as z:
    assert np.array_equal(z["indices"], ix)
    assert np.array_equal(z["gold"], gold)
    hybrid = z["ids"].copy()

def ranking(scores):
    order = np.argsort(
        -np.where(mask,scores,-np.inf),
        axis=1,
        kind="stable"
    )
    pred = np.take_along_axis(ids,order,axis=1)
    valid = np.take_along_axis(mask,order,axis=1)
    return np.where(valid,pred,-1)

def hits(pred,k=10):
    return (pred[:,:k]==gold[:,None]).any(1)

def metrics(pred):
    return {
        f"R{k}":float(hits(pred,k).mean())
        for k in (1,5,10,20,50,100)
        if k<=pred.shape[1]
    }

base_hit = hits(base)

def report(name,pred):
    h = hits(pred)
    print(
        name,metrics(pred),
        "gain",int((h&~base_hit).sum()),
        "loss",int((~h&base_hit).sum()),
        flush=True
    )

report("V26 BASELINE",base)
report("V74 CE ONLY",ranking(ce))
report("V71 BERT",bert)
report("V58 TFIDF",tfidf)

def ranks_from_list(rows):
    result = np.full(ids.shape,np.inf,np.float32)

    for i in range(len(ids)):
        lookup = {}
        for r,p in enumerate(rows[i],1):
            if int(p)>=0:
                lookup.setdefault(int(p),r)

        for j in np.flatnonzero(mask[i]):
            result[i,j] = lookup.get(
                int(ids[i,j]),np.inf
            )

    return result

def ranks_from_scores(scores):
    order = np.argsort(
        -np.where(mask,scores,-np.inf),
        axis=1,kind="stable"
    )
    ranks = np.argsort(order,axis=1)+1
    return np.where(mask,ranks,np.inf)

r_ce = ranks_from_scores(ce)
r_bert = ranks_from_list(bert)
r_bert66 = ranks_from_list(bert66)
r_tfidf = ranks_from_list(tfidf)
r_base = ranks_from_list(base)
r_hybrid = ranks_from_list(hybrid)

def norm_ce():
    result = np.zeros_like(ce)

    for i in range(len(ce)):
        valid = mask[i]
        v = ce[i,valid]
        result[i,valid] = (
            (v-v.mean()) / max(v.std(),1e-6)
        )

    return result

ce_norm = norm_ce()



cfg = json.loads(
    (O/"ranking_fusion_v75/best.json").read_text(
        encoding="utf-8-sig"
    )
)

assert cfg["method"] == "rrf"
assert cfg["k"] == 30
assert cfg["ce"] == 1.0
assert cfg["bert"] == 0.25
assert cfg["tfidf"] == 0.25
assert cfg["v26"] == 0.5
assert cfg["hybrid"] == 0.5

k = cfg["k"]

score = (
    cfg["ce"]/(k+r_ce)
    +cfg["bert"]/(k+r_bert)
    +cfg["tfidf"]/(k+r_tfidf)
    +cfg["v26"]/(k+r_base)
    +cfg["hybrid"]/(k+r_hybrid)
)

pred = ranking(score)
report("V77 FIXED HOLDOUT",pred)

np.savez_compressed(
    S/"fixed_holdout.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    scores=np.where(mask,score,-np.inf),
    predictions=pred[:,:10]
)

result = {
    "config":cfg,
    "baseline":metrics(base),
    "selected":metrics(pred),
    "gain":int((hits(pred)&~base_hit).sum()),
    "loss":int((~hits(pred)&base_hit).sum())
}

(S/"summary.json").write_text(
    json.dumps(result,indent=2),
    encoding="utf-8"
)

print(json.dumps(result,indent=2))
print("V77 FINISHED - NO HOLDOUT TUNING")
