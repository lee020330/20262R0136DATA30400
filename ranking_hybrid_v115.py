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
S = O / "hybrid_retrieval_v115"
S.mkdir(parents=True, exist_ok=True)

with np.load(O / "expanded_fusion_v98/best_tune.npz") as z:
    ix = z["indices"].copy()
    gold = z["gold"].copy()
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    base = z["predictions"].copy()

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(O / "hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["tune_indices"])
    assert not np.intersect1d(ix, z["holdout_indices"]).size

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

assert abs(base_hit.mean() - .719) < 1e-8

print("ALIGNMENT PASSED")
print("V98 BASELINE", metrics(base))
print("CPU ONLY")
print("NO TRAINING")
print("TUNE ONLY")

models = {}
sources = {}

def load_aligned(path):

    with np.load(path) as z:

        key = next(
            (
                k for k in (
                    "predictions",
                    "after",
                    "pred",
                    "ranking"
                )
                if k in z
            ),
            None
        )

        if key is None:
            raise ValueError("prediction key missing")

        if "gold" not in z or "indices" not in z:
            raise ValueError("alignment metadata missing")

        pred = z[key].copy()
        g = z["gold"].copy()

        if "global_indices" in z:
            source = z["global_indices"].copy()
            targets = [gix]
        else:
            source = z["indices"].copy()
            targets = [ix, gix]

    if pred.ndim != 2 or pred.shape[1] < 10:
        raise ValueError("invalid prediction shape")

    if not np.issubdtype(pred.dtype, np.integer):
        raise ValueError("noninteger prediction")

    if len(source) != len(pred) or len(g) != len(pred):
        raise ValueError("row count mismatch")

    if len(np.unique(source)) != len(source):
        raise ValueError("duplicate indices")

    if (pred >= 50000).any() or (pred < -1).any():
        raise ValueError("invalid product ID")

    lookup = {int(v): j for j, v in enumerate(source)}

    for target in targets:

        if not all(int(v) in lookup for v in target):
            continue

        order = np.asarray([
            lookup[int(v)] for v in target
        ])

        if np.array_equal(g[order], gold):
            return pred[order].astype(np.int32)

    raise ValueError("alignment failed")

def add(name, path):

    path = Path(path)

    if not path.is_file():
        print("MISSING", path)
        return False

    try:
        pred = load_aligned(path)
    except Exception as e:
        print("SKIPPED", path, str(e))
        return False

    if any(np.array_equal(pred, p) for p in models.values()):
        print("DUPLICATE", name)
        return False

    models[name] = pred
    sources[name] = str(path)

    h = hits(pred, 10)
    covered = (pred == gold[:, None]).any(1)

    print(
        "LOADED", name,
        metrics(pred),
        "recover", int((h & ~base_hit).sum()),
        "outside_pool", int((covered & ~base_pool).sum()),
        flush=True
    )

    return True

add(
    "V71",
    O / "retriever_dual_v71/20261127231946216912/tune_predictions.npz"
)

add(
    "V66",
    O / "retriever_balanced_v66/20261127231121179859/best_tune.npz"
)

families = {
    "V87": "retriever_inbatch_v87",
    "V101": "multivector_bert_v101",
    "V102": "field_retrieval_v102",
    "V103": "retrieval_fusion_v103"
}

for name, folder in families.items():

    paths = sorted(
        (O / folder).rglob("*.npz")
    )

    paths = [
        p for p in paths
        if "smoke" not in str(p).lower()
        and "holdout" not in str(p).lower()
        and (
            "best" in p.stem.lower()
            or "prediction" in p.stem.lower()
        )
    ]

    for j, p in enumerate(paths):
        add(f"{name}_{j}", p)

add(
    "V114",
    O / "sparse_fusion_v114/best_sparse_tune.npz"
)

source_file = O / "sparse_fusion_v114/sources.json"

if source_file.is_file():

    sparse_sources = json.loads(
        source_file.read_text(encoding="utf-8-sig")
    )

    for name, path in sparse_sources.items():
        add("SPARSE_" + name, path)

assert len(models) >= 2

print("MODEL COUNT", len(models))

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

pool_records = []
best_pools = {}

print("\n===== EXPANDED HYBRID POOLS =====")

for k in (10, 30, 60):

    dense = group_score(dense_names, k)
    sparse = group_score(sparse_names, k)

    for wd, ws in (
        (1., 0.),
        (0., 1.),
        (1., .25),
        (1., .5),
        (1., 1.),
        (.5, 1.)
    ):

        score = wd * dense + ws * sparse

        for budget in (250, 300):

            pred = build_pool(score, budget)

            m = pool_metrics(pred)

            assert np.array_equal(
                pred[:, :10], base[:, :10]
            )

            info = {
                "k": k,
                "dense_weight": wd,
                "sparse_weight": ws,
                "budget": budget,
                **m
            }

            pool_records.append(info)

            key = (
                m["coverage"],
                -m["mean_pool_size"]
            )

            if (
                budget not in best_pools
                or key > best_pools[budget][0]
            ):

                best_pools[budget] = (
                    key,
                    info.copy(),
                    pred.copy()
                )

                print("NEW BEST POOL", info, flush=True)

print("\n===== RESIDUAL FUSION =====")

baseline = metrics(base)

best_final = (
    (
        baseline["R10"],
        baseline["R5"],
        baseline["R1"]
    ),
    {
        "method": "V98",
        **baseline,
        "gain": 0,
        "loss": 0
    },
    base.copy()
)

fusion_records = []

base_valid = base >= 0

def align_to_base(signal):

    result = np.zeros(
        base.shape, dtype=np.float32
    )

    for i in range(N):

        lookup = {
            int(p): j
            for j, p in enumerate(union[i])
            if p >= 0
        }

        for j in np.flatnonzero(base_valid[i]):

            result[i, j] = signal[
                i, lookup[int(base[i, j])]
            ]

    return result

for k in (10, 30, 60):

    anchor = np.broadcast_to(
        1 / (k + np.arange(1, base.shape[1] + 1)),
        base.shape
    )

    dense = group_score(dense_names, k)
    sparse = group_score(sparse_names, k)

    signals = {
        "dense_group": dense,
        "sparse_group": sparse,
        "hybrid_group": dense + sparse,
        "dense_strong": dense + .25 * sparse
    }

    for name, r in rank_cache.items():

        if not name.startswith("SPARSE_"):
            signals[name] = 1 / (k + r)

    for name, signal in signals.items():

        sig = align_to_base(signal)

        for w, protected, end in product(
            (.025, .05, .1, .25, .5),
            (0, 5, 7),
            (20, 30, 50)
        ):

            if end > base.shape[1]:
                continue

            score = (
                anchor[:, protected:end]
                + w * sig[:, protected:end]
            )

            valid = base_valid[:, protected:end]

            order = np.argsort(
                -np.where(valid, score, -np.inf),
                axis=1,
                kind="stable"
            )

            pred = base.copy()

            pred[:, protected:end] = np.take_along_axis(
                base[:, protected:end],
                order,
                axis=1
            )

            h = hits(pred, 10)

            m = metrics(pred)

            info = {
                "method": "residual_rrf",
                "signal": name,
                "k": k,
                "weight": w,
                "protected": protected,
                "end": end,
                **m,
                "gain": int((h & ~base_hit).sum()),
                "loss": int((~h & base_hit).sum())
            }

            fusion_records.append(info)

            key = (
                m["R10"],
                m["R5"],
                m["R1"]
            )

            if key > best_final[0]:

                best_final = (
                    key,
                    info.copy(),
                    pred.copy()
                )

                print("NEW BEST FINAL", info, flush=True)

for budget, (_, info, pred) in best_pools.items():

    np.savez_compressed(
        S / f"pool_top{budget}_tune.npz",
        indices=ix,
        global_indices=gix,
        gold=gold,
        ids=pred,
        mask=pred >= 0,
        predictions=pred
    )

    (S / f"pool_top{budget}_best.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )

_, info, pred = best_final

np.savez_compressed(
    S / "best_tune.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=ids,
    mask=mask,
    predictions=pred
)

summary = {
    "baseline": baseline,
    "best_final": info,
    "union_coverage": float(union_hit.mean()),
    "top10_oracle": float(oracle.mean()),
    "pools": {
        str(k): v[1]
        for k, v in best_pools.items()
    },
    "sources": sources
}

(S / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

(S / "pool_trials.json").write_text(
    json.dumps(pool_records, indent=2),
    encoding="utf-8"
)

(S / "fusion_trials.json").write_text(
    json.dumps(fusion_records, indent=2),
    encoding="utf-8"
)

print("\n===== V115 FINAL =====")
print("MODELS", list(models))
print("V98 BASELINE", baseline)
print("V115 BEST FINAL", info)

for budget, (_, cfg, _) in best_pools.items():
    print("BEST POOL", budget, cfg)

print("FULL UNION COVERAGE", float(union_hit.mean()))
print("TOP10 ORACLE", float(oracle.mean()))
print("TOTAL TRIALS", len(pool_records) + len(fusion_records))
print("ELAPSED", time.time() - started)
print("OUTPUT", S)
print("V115 FINISHED - TUNE ONLY")
