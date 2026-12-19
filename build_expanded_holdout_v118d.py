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
import numpy as np

started = time.time()

O = Path("outputs")
S = O / "expanded_holdout_v118d"
S.mkdir(parents=True, exist_ok=True)

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    gold = z["gold"].copy()
    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    old = np.where(z["mask"][hold], z["ids"][hold], -1)

vi = np.load(O/"multi_review_attention_v16/val_indices.npy")
g = gold[hold]

assert len(hold) == 1000
assert not np.intersect1d(tune, hold).size

with np.load(O/"reviewwise_score_v26/validation_results.npz") as z:
    assert np.array_equal(z["gold"], gold)
    base = z["predictions"][hold].copy()

def aligned(path, key):
    with np.load(O/path, allow_pickle=False) as z:
        ix = z["indices"]
        assert len(np.unique(ix)) == len(ix)
        assert set(ix.tolist()) == set(vi[hold].tolist())
        lookup = {int(v): j for j,v in enumerate(ix)}
        order = [lookup[int(v)] for v in vi[hold]]
        assert np.array_equal(z["gold"][order], g)
        arr = z[key][order].copy()
        assert ((arr >= 0) & (arr < 50000)).all()
        return arr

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

sources = {
    "V71": bert,
    "V66": bert66,
    "V58": tfidf,
    "V15": old
}

configs = json.loads(
    (O/"hybrid_retrieval_v73/best.json").read_text(
        encoding="utf-8-sig"
    )
)

def fuse(config, budget=100):
    weights = config["weights"]
    k = config["rrf_k"]
    preserve = config["preserve_v26"]
    result = np.full((len(g),budget),-1,np.int32)

    for i in range(len(g)):
        scores = {}

        for name, rows in sources.items():
            w = weights[name]
            if w == 0:
                continue

            seen = set()

            for r,p in enumerate(rows[i],1):
                p = int(p)

                if p < 0 or p in seen:
                    continue

                seen.add(p)
                scores[p] = scores.get(p,0.) + w/(k+r)

        order = sorted(
            scores,
            key=lambda p:(-scores[p],p)
        )

        if preserve:
            first = list(dict.fromkeys(
                int(p) for p in base[i] if p >= 0
            ))
            seen = set(first)
            order = first + [
                p for p in order if p not in seen
            ]

        row = order[:budget]
        result[i,:len(row)] = row

    return result

def metrics(pred):
    return {
        f"R{k}":float(
            (pred[:,:k]==g[:,None]).any(1).mean()
        )
        for k in (1,5,10,20,50,100,200,300)
        if k <= pred.shape[1]
    }



print("ALIGNMENT PASSED")
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")

cfg = json.loads(
    (O / "hybrid_expansion_v96/best.json").read_text(
        encoding="utf-8-sig"
    )
)

assert cfg["name"] == "preserve200"
assert cfg["budget"] == 200
assert cfg["sources"] == ["top200_preserve"]

config = configs["top200_preserve"]

print("FIXED V73 CONFIG", config)
print("FIXED V96 CONFIG", cfg)

source = fuse(config, budget=200)

with np.load(
    O / "field_holdout_v118c/fixed_holdout.npz"
) as z:

    ix = z["indices"].copy()
    gold = z["gold"].copy()
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    anchor = z["scores"].copy()
    base = z["predictions"].copy()

assert np.array_equal(ix, hold)
assert np.array_equal(gold, g)

with np.load(
    O / "hybrid_ce_holdout_v77/results_1000.npz"
) as z:

    assert np.array_equal(ix, z["indices"])
    assert np.array_equal(gold, z["gold"])
    assert np.array_equal(ids, z["ids"])
    assert np.array_equal(mask, z["mask"])

    ce = z["scores"].copy()

assert np.isfinite(ce[mask]).all()
assert np.isfinite(anchor[mask]).all()

N = len(ix)
budget = 200

expanded = np.full(
    (N, budget), -1, dtype=np.int32
)

for i in range(N):

    original = [
        int(p) for p in base[i]
        if p >= 0
    ]

    seen = set(original)

    scores = {}

    for rank, p in enumerate(source[i], 1):

        p = int(p)

        if p < 0 or p in seen or p in scores:
            continue

        scores[p] = 1. / (60 + rank)

    extra = sorted(
        scores,
        key=lambda p: (-scores[p], p)
    )

    row = (original + extra)[:budget]

    expanded[i, :len(row)] = row

    assert len(row) == len(set(row))
    assert row[:len(original)] == original

new_mask = expanded >= 0

assert np.array_equal(
    expanded[:, :10], base[:, :10]
)

ce_cache = np.full(
    expanded.shape,
    -np.inf,
    dtype=np.float32
)

anchor_cache = np.full(
    expanded.shape,
    -np.inf,
    dtype=np.float64
)

cached = np.zeros(
    expanded.shape, dtype=bool
)

for i in range(N):

    lookup = {
        int(ids[i, j]): j
        for j in np.flatnonzero(mask[i])
    }

    for j in np.flatnonzero(new_mask[i]):

        p = int(expanded[i, j])

        if p in lookup:

            old_j = lookup[p]

            ce_cache[i, j] = ce[i, old_j]
            anchor_cache[i, j] = anchor[i, old_j]
            cached[i, j] = True

pending = new_mask & ~cached

assert cached.sum() == mask.sum()
assert np.isfinite(ce_cache[cached]).all()
assert np.isfinite(anchor_cache[cached]).all()

assert not np.any(cached & pending)
assert np.array_equal(
    cached | pending, new_mask
)

old_hit = (
    (ids == gold[:, None]) & mask
).any(1)

new_hit = (
    (expanded == gold[:, None]) & new_mask
).any(1)

assert np.all(new_hit[old_hit])

old10 = (
    base[:, :10] == gold[:, None]
).any(1)

new10 = (
    expanded[:, :10] == gold[:, None]
).any(1)

assert np.array_equal(old10, new10)

result = {
    "queries": N,
    "budget": budget,
    "old_coverage": float(old_hit.mean()),
    "new_coverage": float(new_hit.mean()),
    "new_gold": int((new_hit & ~old_hit).sum()),
    "R10_preserved": float(new10.mean()),
    "cached_pairs": int(cached.sum()),
    "pending_pairs": int(pending.sum()),
    "mean_pool_size": float(new_mask.sum(1).mean())
}

np.savez_compressed(
    S / "top200_preserve_holdout.npz",
    indices=ix,
    gold=gold,
    ids=source,
    mask=source >= 0
)

np.savez_compressed(
    S / "pool_top200_holdout.npz",
    indices=ix,
    gold=gold,
    ids=expanded,
    mask=new_mask,
    cached=cached,
    pending=pending,
    ce_scores=ce_cache,
    anchor_scores=anchor_cache,
    baseline=base
)

(S / "summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== V118D-1 FINAL =====")
print(json.dumps(result, indent=2))
print("TOP10 PRESERVATION PASSED")
print("CACHE REUSE PASSED")
print("ELAPSED", time.time()-started)
print("OUTPUT", S)
print("V118D-1 FINISHED - NO HOLDOUT TUNING")
