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
S = O / "hybrid_retrieval_v73"
S.mkdir(exist_ok=True)

with np.load(O / "hybrid_retrieval_v15/pool_top300.npz") as z:
    gold = z["gold"].copy()
    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    old = z["ids"].copy()
    mask = z["mask"].astype(bool)

assert len(gold) == 2000
assert len(tune) == len(hold) == 1000
assert not np.intersect1d(tune, hold).size

with np.load(O / "reviewwise_score_v26/validation_results.npz") as z:
    assert np.array_equal(z["gold"], gold)
    assert np.array_equal(z["tune_indices"], tune)
    base = z["predictions"][tune].copy()

vi = np.load(O / "multi_review_attention_v16/val_indices.npy")

assert len(vi) == len(gold)
assert len(np.unique(vi)) == len(vi)

global_tune = vi[tune]

def aligned(path, key):
    with np.load(path, allow_pickle=False) as z:
        ix = z["indices"]
        pred = z[key]

        assert len(ix) == len(pred)
        assert len(np.unique(ix)) == len(ix)
        assert set(ix.tolist()) == set(global_tune.tolist())

        loc = {int(x): j for j, x in enumerate(ix)}
        order = np.array([loc[int(i)] for i in global_tune])

        arr = pred[order]
        aligned_gold = z["gold"][order]

        assert np.array_equal(aligned_gold, gold[tune])
        assert ((arr >= 0) & (arr < 50000)).all()

        print(
            "ALIGNMENT PASSED:", path,
            "rows:", len(arr),
            "gold agreement: 100%",
            flush=True
        )

        return arr


bert = aligned(
    O / "retriever_dual_v71/20261127231946216912/tune_predictions.npz",
    "after"
)

bert66 = aligned(
    O / "retriever_balanced_v66/20261127231121179859/best_tune.npz",
    "after"
)

sparse = aligned(
    O / "tfidf_wordchar_v58/best_tune.npz",
    "predictions"
)

old = np.where(mask[tune], old[tune], -1)
g = gold[tune]

def metrics(pred):
    return {
        f"R{k}": round(
            float((pred[:, :k] == g[:, None]).any(1).mean()), 4
        )
        for k in (1, 10, 20, 50, 100, 200, 300)
        if k <= pred.shape[1]
    }

def coverage(pred):
    return (pred == g[:, None]).any(1)

print("V71", metrics(bert), flush=True)
print("V66", metrics(bert66), flush=True)
print("V58", metrics(sparse), flush=True)
print("V15", metrics(old), flush=True)
print("V26", metrics(base), flush=True)

sources = [bert, sparse, old, bert66]
names = ["V71", "V58", "V15", "V66"]

def fuse(weights, rrf_k, preserve):
    result = np.full((len(g), 300), -1, dtype=np.int32)

    for i in range(len(g)):
        scores = {}

        for rows, w in zip(sources, weights):
            if w == 0:
                continue

            seen = set()
            for r, p in enumerate(rows[i], 1):
                p = int(p)
                if p < 0 or p in seen:
                    continue
                seen.add(p)
                scores[p] = scores.get(p, 0.0) + w / (rrf_k + r)

        order = sorted(scores, key=lambda p: (-scores[p], p))

        if preserve:
            first = list(dict.fromkeys(
                int(p) for p in base[i] if p >= 0
            ))
            used = set(first)
            order = first + [p for p in order if p not in used]

        order = order[:300]
        result[i, :len(order)] = order

    return result

union_hit = np.zeros(len(g), dtype=bool)
for name, arr in zip(names, sources):
    hit = coverage(arr)
    print(name, "coverage", hit.mean(), flush=True)
    union_hit |= hit

print("UNION COVERAGE", union_hit.mean(), flush=True)

configs = [(1., 0., 0., 0.)]

configs += [
    (1., ws, wo, w66)
    for ws, wo, w66 in product(
        (0., 0.25, 0.5, 1.),
        (0., 0.25, 0.5, 1.),
        (0., 0.25)
    )
]

configs = list(dict.fromkeys(configs))
records = []
best = {}

for weights in configs:
    for k in (20, 60):
        for preserve in (False, True):
            pred = fuse(weights, k, preserve)
            m = metrics(pred)

            info = {
                "weights": dict(zip(names, weights)),
                "rrf_k": k,
                "preserve_v26": preserve,
                **m
            }
            records.append(info)

            for budget in (50, 100, 200, 300):
                key = (budget, preserve)

                value = (
                    m[f"R{budget}"],
                    m["R50"],
                    m["R10"]
                )

                if key not in best or value > best[key][0]:
                    best[key] = (value, info.copy(), pred.copy())
                    print("NEW BEST", budget, info, flush=True)

summary = {}

for (budget, preserve), (_, info, pred) in best.items():
    tag = f"top{budget}_{'preserve' if preserve else 'free'}"
    arr = pred[:, :budget]

    np.savez_compressed(
        S / f"{tag}_tune.npz",
        ids=arr,
        mask=arr >= 0,
        indices=tune,
        gold=g
    )

    summary[tag] = info
    print("FINAL", tag, info, flush=True)

(S / "results.json").write_text(
    json.dumps(records, indent=2), encoding="utf-8"
)

(S / "best.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

with np.load(O / "reviewwise_score_v26/validation_results.npz") as z:
    old_ids = z["ids"][tune]
    old_mask = z["mask"][tune]

for preserve in (False, True):
    key = (100, preserve)
    arr = best[key][2][:, :100]

    reuse = 0
    missing = 0

    for i in range(len(g)):
        cached = set(map(int, old_ids[i, old_mask[i]]))
        valid = [int(p) for p in arr[i] if p >= 0]

        reuse += sum(p in cached for p in valid)
        missing += sum(p not in cached for p in valid)

    print(
        "CE CACHE", "preserve", preserve,
        "reuse", reuse,
        "missing", missing,
        "reuse_ratio", reuse / max(1, reuse + missing),
        flush=True
    )

print("V73 FINISHED - TUNE ONLY", flush=True)
