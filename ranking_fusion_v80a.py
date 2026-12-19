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
S = O / "ranking_fusion_v80a"
S.mkdir(exist_ok=True)

with np.load(O/"hybrid_ce_v74/results_1000.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    ce = z["scores"].copy()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    tune = z["tune_indices"]
    hold = z["holdout_indices"]
    assert np.array_equal(ix, tune)
    assert np.array_equal(gold, z["gold"][ix])

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

assert not np.intersect1d(ix, hold).size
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
    "retriever_dual_v71/20261127231946216912/tune_predictions.npz",
    "after"
)

bert66 = aligned(
    "retriever_balanced_v66/20261127231121179859/best_tune.npz",
    "after"
)

tfidf = aligned(
    "tfidf_wordchar_v58/best_tune.npz",
    "predictions"
)

with np.load(O/"hybrid_retrieval_v73/top100_free_tune.npz") as z:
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

with np.load(O/"review_logits_v79/best_tune.npz") as z:
    assert np.array_equal(z["indices"],ix)
    assert np.array_equal(z["ids"],ids)
    assert np.array_equal(z["mask"],mask)
    assert np.array_equal(z["gold"],gold)
    improved_ce = z["scores"].copy()

assert np.isfinite(improved_ce[mask]).all()

original_ce = ce.copy()
ce = improved_ce

report("V79 CE ONLY",ranking(ce))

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

fixed = json.loads(
    (O/"ranking_fusion_v75/best.json").read_text(
        encoding="utf-8-sig"
    )
)

assert fixed["method"] == "rrf"

def fixed_fusion(values):
    k = fixed["k"]
    return (
        fixed["ce"]/(k+ranks_from_scores(values))
        +fixed["bert"]/(k+r_bert)
        +fixed["tfidf"]/(k+r_tfidf)
        +fixed["v26"]/(k+r_base)
        +fixed["hybrid"]/(k+r_hybrid)
    )

old_score = fixed_fusion(original_ce)
new_score = fixed_fusion(ce)

old_pred = ranking(old_score)
new_pred = ranking(new_score)

with np.load(O/"ranking_fusion_v75/best_tune.npz") as z:
    assert np.array_equal(z["indices"],ix)
    assert np.array_equal(z["ids"],ids)
    assert np.array_equal(z["gold"],gold)
    assert np.array_equal(z["predictions"],old_pred[:,:10])

report("V75 EXACT REPRODUCTION",old_pred)
report("V80A FIXED CE REPLACEMENT",new_pred)

old_hit = hits(old_pred)
new_hit = hits(new_pred)

print(
    "V80A VS V75",
    "gain",int((new_hit&~old_hit).sum()),
    "loss",int((~new_hit&old_hit).sum()),
    flush=True
)

np.savez_compressed(
    S/"fixed_tune.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    scores=np.where(mask,new_score,-np.inf),
    predictions=new_pred
)

records = []
best = None

def trial(score,config):
    global best

    pred = ranking(score)
    h = hits(pred)
    r10 = float(h.mean())
    r5 = float(hits(pred,5).mean())

    info = {
        **config,
        "R10":r10,
        "R5":r5,
        "gain":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum())
    }

    records.append(info)

    value = (r10,r5)

    if best is None or value>best[0]:
        best = (
            value,info.copy(),
            pred.copy(),score.copy()
        )
        print("NEW BEST",info,flush=True)

for k in (10,30,60):

    c = 1/(k+r_ce)
    b = 1/(k+r_bert)
    b66 = 1/(k+r_bert66)
    t = 1/(k+r_tfidf)
    v = 1/(k+r_base)
    h = 1/(k+r_hybrid)

    for wb,wt,wv,wh in product(
        (0.,0.25,0.5,1.,2.),
        (0.,0.25,0.5,1.),
        (0.,0.25,0.5,1.,2.),
        (0.,0.25,0.5)
    ):
        score = c+wb*b+wt*t+wv*v+wh*h

        trial(score,{
            "method":"rrf",
            "k":k,
            "ce":1.,
            "bert":wb,
            "tfidf":wt,
            "v26":wv,
            "hybrid":wh
        })

    for wb,wb66,wt,wv in product(
        (0.5,1.,2.),
        (0.1,0.25,0.5),
        (0.,0.25,0.5),
        (0.25,0.5,1.,2.)
    ):
        score = c+wb*b+wb66*b66+wt*t+wv*v

        trial(score,{
            "method":"rrf_dual",
            "k":k,
            "ce":1.,
            "bert":wb,
            "bert66":wb66,
            "tfidf":wt,
            "v26":wv
        })

for wb,wt,wv,wh in product(
    (0.,0.25,0.5,1.,2.),
    (0.,0.25,0.5,1.),
    (0.,0.25,0.5,1.,2.),
    (0.,0.25,0.5)
):
    score = (
        ce_norm
        +wb*20/(20+r_bert)
        +wt*20/(20+r_tfidf)
        +wv*20/(20+r_base)
        +wh*20/(20+r_hybrid)
    )

    trial(score,{
        "method":"normalized_ce",
        "bert":wb,
        "tfidf":wt,
        "v26":wv,
        "hybrid":wh
    })

_,info,pred,score = best

report("V80A FINAL",pred)

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    scores=np.where(mask,score,-np.inf),
    predictions=pred[:,:10]
)

(S/"best.json").write_text(
    json.dumps(info,indent=2),encoding="utf-8"
)

(S/"trials.json").write_text(
    json.dumps(records,indent=2),encoding="utf-8"
)

print("TOTAL TRIALS",len(records))
print("V80A BEST",json.dumps(info))
print("V80A FINISHED - TUNE ONLY")
