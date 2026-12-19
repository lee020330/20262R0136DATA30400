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

O = Path("outputs")
S = O / "hybrid_holdout_v77"
S.mkdir(exist_ok=True)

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

print("V26 HOLDOUT",metrics(base))
print("V71 HOLDOUT",metrics(bert))
print("V58 HOLDOUT",metrics(tfidf))

for mode in ("preserve","free"):
    tag = f"top100_{mode}"
    config = configs[tag]
    arr = fuse(config)

    print("FIXED CONFIG",tag,config)
    print("HOLDOUT",tag,metrics(arr))

    np.savez_compressed(
        S/f"{tag}_holdout.npz",
        ids=arr,
        mask=arr>=0,
        indices=hold,
        gold=g
    )

print("V77A FINISHED")
