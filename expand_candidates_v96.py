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
S = O / "hybrid_expansion_v96"
S.mkdir(exist_ok=True)

with np.load(O / "late_fusion_v92/best_tune.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    anchor = z["scores"].copy()

with np.load(O / "hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["tune_indices"])
    assert np.array_equal(gold, z["gold"][ix])
    assert not np.intersect1d(ix, z["holdout_indices"]).size

with np.load(O / "hybrid_ce_v74/results_1000.npz") as z:
    assert np.array_equal(ix, z["indices"])
    assert np.array_equal(gold, z["gold"])
    assert np.array_equal(ids, z["ids"])
    assert np.array_equal(mask, z["mask"])
    ce = z["scores"].copy()

assert np.isfinite(ce[mask]).all()
assert np.isfinite(anchor[mask]).all()

def rank_rows(values):
    order = np.argsort(
        -np.where(mask, values, -np.inf),
        axis=1,
        kind="stable"
    )
    pred = np.take_along_axis(ids, order, axis=1)
    valid = np.take_along_axis(mask, order, axis=1)
    return np.where(valid, pred, -1)

def hit(rows, k=None):
    if k is not None:
        rows = rows[:, :k]
    return (rows == gold[:, None]).any(1)

def metrics(rows):
    return {
        f"R{k}": float(hit(rows, k).mean())
        for k in (1, 5, 10, 20, 50, 100, 150, 200, 300)
        if k <= rows.shape[1]
    }

base = rank_rows(anchor)
base_hit = hit(base)
base10 = hit(base, 10)

print("V92 BASELINE", metrics(base))
assert abs(base10.mean() - .717) < 1e-8
assert abs(base_hit.mean() - .932) < 1e-8

sources = {}

for budget in (200, 300):
    for mode in ("preserve", "free"):
        name = f"top{budget}_{mode}"

        with np.load(
            O / "hybrid_retrieval_v73" / f"{name}_tune.npz"
        ) as z:
            assert np.array_equal(ix, z["indices"])
            assert np.array_equal(gold, z["gold"])
            sources[name] = np.where(
                z["mask"], z["ids"], -1
            )

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O / "retriever_dual_v71/20261127231946216912/tune_predictions.npz"
) as z:
    lookup = {
        int(v): j for j, v in enumerate(z["indices"])
    }
    order = [lookup[int(v)] for v in vi[ix]]
    assert np.array_equal(z["gold"][order], gold)
    sources["V71"] = z["after"][order].copy()

with np.load(
    O / "retriever_balanced_v66/20261127231121179859/best_tune.npz"
) as z:
    lookup = {
        int(v): j for j, v in enumerate(z["indices"])
    }
    order = [lookup[int(v)] for v in vi[ix]]
    assert np.array_equal(z["gold"][order], gold)
    sources["V66"] = z["after"][order].copy()

def expand(names, budget, k=60):
    result = np.full(
        (len(ids), budget), -1, dtype=np.int32
    )

    for i in range(len(ids)):
        original = [
            int(p) for p in base[i] if p >= 0
        ]

        seen = set(original)
        scores = {}

        for name in names:
            used = set()

            for rank, p in enumerate(sources[name][i], 1):
                p = int(p)

                if p < 0 or p in seen or p in used:
                    continue

                used.add(p)
                scores[p] = scores.get(p, 0.) + 1. / (k + rank)

        extra = sorted(
            scores,
            key=lambda p: (-scores[p], p)
        )

        row = (original + extra)[:budget]
        result[i, :len(row)] = row

        assert len(row) == len(set(row))
        assert row[:len(original)] == original

    return result

configs = [
    ("preserve200", ["top200_preserve"]),
    ("free200", ["top200_free"]),
    ("preserve300", ["top300_preserve"]),
    ("free300", ["top300_free"]),
    ("dual_bert", ["V71", "V66"]),
    ("hybrid_dual", [
        "top300_preserve", "V71", "V66"
    ]),
    ("all_sources", list(sources))
]

records = []

print("\n===== V96 CANDIDATE EXPANSION =====")

for budget in (150, 200, 250, 300):
    for name, names in configs:
        arr = expand(names, budget)
        h = hit(arr)

        assert np.all(h[base_hit])
        assert np.array_equal(hit(arr, 10), base10)

        added = int((h & ~base_hit).sum())
        pairs = int((arr >= 0).sum())
        old_pairs = int(mask.sum())
        missing = pairs - old_pairs

        info = {
            "name": name,
            "budget": budget,
            "sources": names,
            "R10_preserved": float(base10.mean()),
            "coverage": float(h.mean()),
            "new_gold": added,
            "cached_pairs": old_pairs,
            "new_pairs": missing
        }

        records.append(info)
        print(info, flush=True)

best = max(
    (r for r in records if r["budget"] == 200),
    key=lambda r: (r["coverage"], -r["new_pairs"])
)

expanded = expand(best["sources"], 200)
new_mask = expanded >= 0

ce_cache = np.full(
    expanded.shape, -np.inf, dtype=np.float32
)

anchor_cache = np.full(
    expanded.shape, -np.inf, dtype=np.float64
)

cached = np.zeros(expanded.shape, dtype=bool)

for i in range(len(ids)):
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
assert int(pending.sum()) == best["new_pairs"]

np.savez_compressed(
    S / "pool_top200_tune.npz",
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

(S / "best.json").write_text(
    json.dumps(best, indent=2),
    encoding="utf-8"
)

(S / "trials.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n===== V96 BEST TOP200 =====")
print(json.dumps(best, indent=2))
print("FINAL COVERAGE", float(hit(expanded).mean()))
print("RECOVERED MISSING GOLD", int((hit(expanded) & ~base_hit).sum()))
print("CACHE REUSE", int(cached.sum()))
print("NEW CE REQUIRED", int(pending.sum()))
print("V96 FINISHED - TUNE ONLY")
