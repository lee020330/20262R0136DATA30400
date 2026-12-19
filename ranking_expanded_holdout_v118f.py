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
import time
from pathlib import Path
from itertools import product
import numpy as np

O = Path("outputs")
S = O / "expanded_fusion_holdout_v118f"
S.mkdir(exist_ok=True)
started = time.time()

with np.load(O/"expanded_ce_holdout_v118e/results_1000.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    cached = z["cached"].astype(bool)
    ce = z["scores"].copy()
    anchor = z["anchor_scores"].copy()
    base = z["baseline"].copy()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["holdout_indices"])
    assert np.array_equal(gold, z["gold"][ix])
    assert not np.intersect1d(ix,z["tune_indices"]).size

assert ids.shape == (1000,200)
assert np.isfinite(ce[mask]).all()
assert np.isfinite(anchor[cached]).all()
assert np.array_equal(mask,ids>=0)

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

def aligned(path,key):
    with np.load(O/path) as z:
        indices = z["indices"]
        assert len(np.unique(indices)) == len(indices)
        lookup = {
            int(v):j for j,v in enumerate(indices)
        }
        order = [lookup[int(v)] for v in vi[ix]]
        assert np.array_equal(z["gold"][order],gold)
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

with np.load(
    O/"reviewwise_score_v26/validation_results.npz"
) as z:
    assert np.array_equal(gold,z["gold"][ix])
    v26 = z["predictions"][ix].copy()
    v26_ids = z["ids"][ix].copy()
    v26_mask = z["mask"][ix].astype(bool)
    v26_scores = z["stack_scores"][ix].copy()

with np.load(
    O/"expanded_holdout_v118d/top200_preserve_holdout.npz"
) as z:
    assert np.array_equal(ix,z["indices"])
    assert np.array_equal(gold,z["gold"])
    hybrid = np.where(z["mask"],z["ids"],-1)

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
        for k in (1,5,10,20,50,100,150,200)
        if k<=pred.shape[1]
    }

base_hit = hits(base)

assert abs(base_hit.mean()-.710)<1e-8
assert abs(hits(ids,200).mean()-.974)<1e-8

new_gold = (
    (ids==gold[:,None]) & mask & ~cached
).any(1)

assert new_gold.sum()==30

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

def ranks_from_scores(scores,valid):
    order = np.argsort(
        -np.where(valid,scores,-np.inf),
        axis=1,
        kind="stable"
    )

    ranks = np.argsort(order,axis=1)+1

    return np.where(valid,ranks,np.inf)

def source_ranking(source_ids,source_mask,source_scores):
    order = np.argsort(
        -np.where(source_mask,source_scores,-np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(
        source_ids,order,axis=1
    )

    valid = np.take_along_axis(
        source_mask,order,axis=1
    )

    return np.where(valid,pred,-1)

v26_full = source_ranking(
    v26_ids,v26_mask,v26_scores
)

r_anchor = ranks_from_list(base)
r_extended = ranks_from_list(ids)
r_ce = ranks_from_scores(ce,mask)
r_oldce = ranks_from_scores(ce,cached)

r_bert = ranks_from_list(bert)
r_bert66 = ranks_from_list(bert66)
r_tfidf = ranks_from_list(tfidf)
r_v26 = ranks_from_list(v26)
r_v26full = ranks_from_list(v26_full)
r_hybrid = ranks_from_list(hybrid)

assert np.array_equal(
    ranking(1/(30+r_extended))[:,:100],
    base
)

def report(name,pred):
    h = hits(pred)

    print(
        name,metrics(pred),
        "gain",int((h&~base_hit).sum()),
        "loss",int((~h&base_hit).sum()),
        "new_gold_top10",int((h&new_gold).sum()),
        flush=True
    )



print("ALIGNMENT PASSED")
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")

cfg = json.loads(
    (O / "expanded_fusion_v98/best.json").read_text(
        encoding="utf-8-sig"
    )
)

assert cfg["method"] == "boundary"
assert cfg["signal"] == "multi"
assert cfg["k"] == 10
assert cfg["protected"] == 0
assert cfg["end"] == 30
assert cfg["weight"] == .25

print("FIXED CONFIG", cfg)

k = cfg["k"]
protected = cfg["protected"]
end = cfg["end"]
w = cfg["weight"]

a = 1 / (k + r_extended)
c = 1 / (k + r_ce)
b = 1 / (k + r_bert)
h = 1 / (k + r_hybrid)

signal = .5 * c + .3 * b + .2 * h

eligible = (
    (r_extended > protected)
    & (
        (r_extended <= end)
        | (~cached)
    )
    & mask
)

score = a.copy()

score[eligible] += (
    w * signal[eligible]
)

if protected > 0:

    keep = (
        r_extended <= protected
    )

    score[keep] += 10.

score = np.where(
    mask, score, -np.inf
)

pred = ranking(score)

assert np.array_equal(
    np.sort(pred, axis=1),
    np.sort(
        np.where(mask, ids, -1),
        axis=1
    )
)

assert np.isfinite(
    score[mask]
).all()

final_hit = hits(pred)

result = {
    "config": cfg,
    "V92_holdout": metrics(base),
    "V98_holdout": metrics(pred),
    "gain": int(
        (final_hit & ~base_hit).sum()
    ),
    "loss": int(
        (~final_hit & base_hit).sum()
    ),
    "new_gold_top10": int(
        (final_hit & new_gold).sum()
    ),
    "changed_queries": int(
        (
            pred[:, :10] != base[:, :10]
        ).any(1).sum()
    ),
    "coverage": float(
        hits(pred, 200).mean()
    )
}

np.savez_compressed(
    S / "fixed_holdout.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    cached=cached,
    scores=score,
    predictions=pred
)

(S / "summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== V118F-1 FINAL =====")

report("V92 HOLDOUT", base)
report("V98 HOLDOUT", pred)

print(
    "GAIN",
    result["gain"]
)

print(
    "LOSS",
    result["loss"]
)

print(
    "NEW GOLD TOP10",
    result["new_gold_top10"]
)

print(
    "CHANGED QUERIES",
    result["changed_queries"]
)

print(
    "COVERAGE",
    result["coverage"]
)

print("\n===== V98 HOLDOUT ERROR ANALYSIS =====")

hit_matrix = pred == gold[:, None]

ranks = np.where(
    hit_matrix.any(1),
    hit_matrix.argmax(1) + 1,
    9999
)

for lo, hi in (
    (1, 5),
    (6, 10),
    (11, 12),
    (13, 15),
    (16, 20),
    (21, 30),
    (31, 50),
    (51, 100),
    (101, 200),
    (9999, 9999)
):

    print(
        f"Rank {lo}-{hi}:",
        int(
            ((ranks >= lo) & (ranks <= hi)).sum()
        )
    )

print("ELAPSED", round(time.time()-started, 2))
print("OUTPUT", S)
print("V118F-1 FINISHED - NO HOLDOUT TUNING")
