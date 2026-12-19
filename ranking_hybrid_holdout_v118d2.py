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

started = time.time()

O = Path("outputs")
S = O / "hybrid_holdout_v118d2"
S.mkdir(parents=True, exist_ok=True)

with np.load(O / "expanded_fusion_holdout_v118f/fixed_holdout.npz") as z:
    ix = z["indices"].copy()
    gold = z["gold"].copy()
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    base = z["predictions"].copy()

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(O / "hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["holdout_indices"])
    assert not np.intersect1d(ix, z["tune_indices"]).size

gix = vi[ix]
N = len(ix)

def hits(pred, k):
    return (pred[:, :k] == gold[:, None]).any(1)

def metrics(pred):
    return {
        f"R{k}": float(hits(pred, k).mean())
        for k in (1, 5, 10, 20, 50, 100, 200, 250, 300)
        if k <= pred.shape[1]
    }

base_hit = hits(base, 10)
base_pool = ((ids == gold[:, None]) & mask).any(1)

assert abs(base_hit.mean() - .711) < 1e-8

print("ALIGNMENT PASSED")
print("V98 BASELINE", metrics(base))
print("CPU ONLY")
print("NO TRAINING")
print("NO HOLDOUT PARAMETER SEARCH")



D = O / "retriever_holdout_v118d2"
SP = O / "sparse_holdout_v118d2"

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:
    assert np.array_equal(ix,z["holdout_indices"])
    assert np.array_equal(gold,z["gold"][ix])
    assert not np.intersect1d(
        ix,z["tune_indices"]
    ).size

assert len(ix)==1000
assert ids.shape==(1000,200)
assert np.array_equal(mask,ids>=0)

source_map = {
    "V71": (
        O/"dual_holdout_v71/20261127231946216912/predictions.npz",
        "V71"
    ),
    "V66": (
        O/"balanced_holdout_v66/20261127231121179859/predictions.npz",
        "V66"
    ),
    "V87_0": (
        D/"V87_0_holdout.npz",
        "predictions"
    ),
    "V87_1": (
        D/"V87_1_holdout.npz",
        "predictions"
    ),
    "V101_1": (
        D/"V101/fixed_holdout.npz",
        "predictions"
    ),
    "V102_1": (
        D/"V102/fixed_holdout.npz",
        "predictions"
    ),
    "V103_0": (
        D/"V103/fixed_holdout.npz",
        "predictions"
    ),
    "V114": (
        SP/"V114_holdout.npz",
        "predictions"
    ),
    "SPARSE_V58": (
        O/"tfidf_v58_holdout/fixed_holdout.npz",
        "predictions"
    ),
    "SPARSE_V113_best_tune": (
        SP/"V113_best_tune_holdout.npz",
        "predictions"
    ),
    "SPARSE_V113_best_recovery_tune": (
        SP/"V113_best_recovery_tune_holdout.npz",
        "predictions"
    ),
    "SPARSE_V111_0": (
        SP/"V111_0_holdout.npz",
        "predictions"
    ),
    "SPARSE_V111_1": (
        SP/"V111_1_holdout.npz",
        "predictions"
    ),
    "SPARSE_V112_0": (
        SP/"V112_0_holdout.npz",
        "predictions"
    ),
    "SPARSE_V112_1": (
        SP/"V112_1_holdout.npz",
        "predictions"
    )
}

original = json.loads(
    (O/"hybrid_retrieval_v115/summary.json")
    .read_text(encoding="utf-8-sig")
)

assert set(source_map)==set(original["sources"])
assert len(source_map)==15

def aligned(path,key):

    assert path.is_file(),path

    with np.load(path) as z:

        pred=z[key].copy()
        g=z["gold"].copy()

        source=(
            z["global_indices"].copy()
            if "global_indices" in z
            else z["indices"].copy()
        )

        targets=(
            [gix]
            if "global_indices" in z
            else [gix,ix]
        )

    assert pred.ndim==2
    assert pred.shape[1]>=10
    assert len(source)==len(pred)==len(g)
    assert len(np.unique(source))==len(source)
    assert np.issubdtype(pred.dtype,np.integer)

    assert ((pred>=-1)&(pred<50000)).all()

    lookup={
        int(v):j
        for j,v in enumerate(source)
    }

    for target in targets:

        if not all(
            int(v) in lookup for v in target
        ):
            continue

        order=np.array([
            lookup[int(v)]
            for v in target
        ])

        if np.array_equal(g[order],gold):

            result=pred[order].astype(np.int32)

            for row in result:

                valid=row[row>=0]

                assert len(valid)==len(
                    np.unique(valid)
                )

            return result

    raise ValueError(f"Alignment failed: {path}")

models={}
sources={}

for name in original["sources"]:

    path,key=source_map[name]

    models[name]=aligned(path,key)

    sources[name]=str(path)

    print(
        "LOADED",
        name,
        models[name].shape,
        metrics(models[name]),
        flush=True
    )

assert len(models)==15

print("ALL 15 SOURCES VERIFIED")
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")

dense_names = [
    n for n in models
    if not n.startswith("SPARSE_")
    and n != "V114"
]

sparse_names = [
    n for n in models
    if n.startswith("SPARSE_")
    or n == "V114"
]

assert dense_names

print("DENSE", dense_names)
print("SPARSE", sparse_names)

print("\n===== COMPLEMENTARITY =====")

union_hit = base_pool.copy()
oracle = base_hit.copy()

for name, pred in models.items():

    union_hit |= (pred == gold[:, None]).any(1)
    oracle |= hits(pred, 10)

print("V98 COVERAGE", float(base_pool.mean()))
print("FULL UNION COVERAGE", float(union_hit.mean()))
print("NEW COVERAGE", int((union_hit & ~base_pool).sum()))
print("TOP10 ORACLE", float(oracle.mean()))

rows = []

for i in range(N):

    seen = set()
    row = []

    for p in [base[i], ids[i, mask[i]]]:

        for x in p:

            x = int(x)

            if x >= 0 and x not in seen:
                row.append(x)
                seen.add(x)

    for pred in models.values():

        for x in pred[i]:

            x = int(x)

            if x >= 0 and x not in seen:
                row.append(x)
                seen.add(x)

    rows.append(row)

width = max(map(len, rows))

union = np.full(
    (N, width), -1, dtype=np.int32
)

for i, row in enumerate(rows):
    union[i, :len(row)] = row

umask = union >= 0

print("MEAN UNION SIZE", float(umask.sum(1).mean()))

def ranks(pred):

    result = np.full(
        union.shape, np.inf, dtype=np.float32
    )

    for i in range(N):

        lookup = {}

        for r, p in enumerate(pred[i], 1):

            if p >= 0:
                lookup.setdefault(int(p), r)

        for j in np.flatnonzero(umask[i]):

            result[i, j] = lookup.get(
                int(union[i, j]), np.inf
            )

    return result

rank_cache = {
    name: ranks(pred)
    for name, pred in models.items()
}

base_rank = ranks(base)

def group_score(names, k):

    if not names:
        return np.zeros(union.shape, np.float32)

    groups = {}

    for n in names:

        family = (
            n.replace("SPARSE_", "").split("_")[0]
        )

        groups.setdefault(family, []).append(n)

    signals = []

    for members in groups.values():

        signals.append(
            np.mean(
                [
                    1 / (k + rank_cache[n])
                    for n in members
                ],
                axis=0
            )
        )

    return np.mean(signals, axis=0)

def build_pool(score, budget):

    output = np.full(
        (N, budget), -1, np.int32
    )

    for i in range(N):

        seen = set()
        keep = []

        for source in (base[i], ids[i, mask[i]]):

            for x in source:

                x = int(x)

                if x >= 0 and x not in seen:

                    keep.append(x)
                    seen.add(x)

        assert len(keep) <= budget

        order = np.argsort(
            -np.where(umask[i], score[i], -np.inf),
            kind="stable"
        )

        for j in order:

            if len(keep) >= budget:
                break

            x = int(union[i, j])

            if x < 0 or x in seen:
                continue

            if score[i, j] <= 0:
                continue

            keep.append(x)
            seen.add(x)

        output[i, :len(keep)] = keep

    return output

def pool_metrics(pred):

    covered = (pred == gold[:, None]).any(1)

    return {
        "coverage": float(covered.mean()),
        "new_gold": int((covered & ~base_pool).sum()),
        "R10_preserved": float(hits(pred, 10).mean()),
        "mean_pool_size": float((pred >= 0).sum(1).mean())
    }



cfg=original["pools"]["300"]

assert cfg["k"]==30
assert cfg["dense_weight"]==1.
assert cfg["sparse_weight"]==.25
assert cfg["budget"]==300

k=cfg["k"]

dense=group_score(dense_names,k)
sparse=group_score(sparse_names,k)

score=(
    cfg["dense_weight"]*dense
    +cfg["sparse_weight"]*sparse
)

pred=build_pool(score,cfg["budget"])

assert pred.shape==(1000,300)

assert np.array_equal(
    pred[:,:200],base
)

for i in range(N):

    old=set(
        map(int,ids[i,mask[i]])
    )

    new=pred[i,pred[i]>=0]

    assert old.issubset(new)
    assert len(new)==len(np.unique(new))

result={
    "config":cfg,
    "source_count":len(models),
    "baseline":metrics(base),
    "pool":pool_metrics(pred),
    "union_coverage":float(union_hit.mean()),
    "top10_oracle":float(oracle.mean())
}

np.savez_compressed(
    S/"pool_top300_holdout.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=pred,
    mask=pred>=0,
    predictions=pred
)

with np.load(
    O/"expanded_ce_holdout_v118e/results_1000.npz"
) as z:

    assert np.array_equal(ix,z["indices"])
    assert np.array_equal(gold,z["gold"])

    ce_ids=z["ids"].copy()
    ce_mask=z["mask"].astype(bool)
    ce_scores=z["scores"].copy()

assert np.isfinite(
    ce_scores[ce_mask]
).all()

new_mask=pred>=0

cached=np.zeros(
    pred.shape,dtype=bool
)

cache_scores=np.full(
    pred.shape,-np.inf,np.float32
)

for i in range(N):

    lookup={
        int(p):float(s)
        for p,s,v in zip(
            ce_ids[i],
            ce_scores[i],
            ce_mask[i]
        )
        if v
    }

    for j in np.flatnonzero(new_mask[i]):

        p=int(pred[i,j])

        if p in lookup:

            cached[i,j]=True
            cache_scores[i,j]=lookup[p]

pending=new_mask&~cached

assert cached.sum()==ce_mask.sum()

assert np.array_equal(
    cached|pending,new_mask
)

assert np.isfinite(
    cache_scores[cached]
).all()

np.savez_compressed(
    S/"pool_top300_ce_ready.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=pred,
    mask=new_mask,
    cached=cached,
    pending=pending,
    ce_scores=cache_scores,
    baseline=base
)

result["cached_pairs"]=int(cached.sum())
result["pending_pairs"]=int(pending.sum())

(S/"summary.json").write_text(
    json.dumps(result,indent=2),
    encoding="utf-8"
)

print("\n===== V118D-2E FINAL =====")
print(json.dumps(result,indent=2))
print("TOP200 PRESERVATION PASSED")
print("CE CACHE ALIGNMENT PASSED")
print("ELAPSED",round(time.time()-started,2))
print("OUTPUT",S)
print("V118D-2E FINISHED")
