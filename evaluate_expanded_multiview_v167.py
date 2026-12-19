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

from pathlib import Path
import json
import time

import numpy as np
import lightgbm as lgb

from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "expanded_multiview_v167"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 42
N_FOLDS = 5
CATALOG_SIZE = 50000

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

base = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

expanded = load(
    O / "expanded_ranker_v146b/expanded_features.npz"
)

semantic = load(
    O / "semantic_cache_v147a/aligned_scores.npz"
)

dense = load(
    O / "multiview_dense_v163/product_embeddings.npz"
)

queries = load(
    O / "residual_dense_v165/query_embeddings.npz"
)

v164 = load(
    O / "attribute_bm25_v164/results.npz"
)

gold = base["gold"].reshape(-1)
groups = base["global_indices"].reshape(-1)
ids = base["ids"]

assert base["mask"].all()

candidates = expanded["candidates"]

N, K = candidates.shape

assert len(gold) == N

assert np.array_equal(
    expanded["global_indices"].reshape(-1),
    groups
)

assert np.array_equal(
    semantic["global_indices"].reshape(-1),
    groups
)

assert np.array_equal(
    semantic["gold"].reshape(-1),
    gold
)

assert np.array_equal(
    semantic["candidates"],
    candidates
)

assert np.array_equal(
    v164["ids"], ids
)

assert np.array_equal(
    v164["gold"].reshape(-1),
    gold
)

assert np.array_equal(
    v164["global_indices"].reshape(-1),
    groups
)

valid = (
    (candidates >= 0)
    & (candidates < CATALOG_SIZE)
)

for i in range(N):

    row = candidates[i, valid[i]]

    assert len(row) == len(np.unique(row))

    assert np.isin(
        ids[i], row
    ).all()

old_mask = np.stack([
    np.isin(candidates[i], ids[i])
    & valid[i]
    for i in range(N)
])

new_mask = valid & ~old_mask

labels = (
    candidates == gold[:, None]
) & valid

old_hit = (
    labels & old_mask
).any(axis=1)

new_hit = (
    labels & new_mask
).any(axis=1)

print("===== V167 CANDIDATE STATUS =====")

print(json.dumps({
    "queries": N,
    "candidate_width": K,
    "old_candidate_recall": float(
        old_hit.mean()
    ),
    "expanded_candidate_recall": float(
        labels.any(axis=1).mean()
    ),
    "new_gold_recovered": int(
        new_hit.sum()
    ),
    "new_candidate_pairs": int(
        new_mask.sum()
    )
}, indent=2))

def ranks_of(ranked):

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

combined = base["combined_scores"]

combined_order = np.argsort(
    -combined,
    axis=1,
    kind="stable"
)

combined_ids = np.take_along_axis(
    ids,
    combined_order,
    axis=1
)

assert np.array_equal(
    v164["candidates"],
    combined_ids[:, :50]
)

v164_scores = v164[
    "semantic_dense_lexical_scores"
]

v164_order = np.argsort(
    -v164_scores,
    axis=1,
    kind="stable"
)

v164_top = np.take_along_axis(
    v164["candidates"],
    v164_order,
    axis=1
)

base_ranked = np.concatenate([
    v164_top,
    combined_ids[:, 50:]
], axis=1)

baseline = ranks_of(base_ranked)

assert np.array_equal(
    baseline,
    v164["semantic_dense_lexical_direct_ranks"]
)

print("\n===== V164 BASELINE REPRODUCED =====")

print("R@10:", float(
    (baseline <= 10).mean()
))

assert np.isclose(
    (baseline <= 10).mean(),
    0.726
)

column_lookup = []

for i in range(N):

    column_lookup.append({
        int(pid): j
        for j, pid in enumerate(candidates[i])
        if valid[i, j]
    })

def align_old(values, source_ids):

    out = np.full(
        candidates.shape,
        np.nan,
        dtype=np.float32
    )

    for i in range(N):

        for j, pid in enumerate(source_ids[i]):

            col = column_lookup[i].get(
                int(pid)
            )

            if col is not None:

                out[i, col] = values[i, j]

    return out

base_position = np.broadcast_to(
    np.arange(1, 101)[None, :],
    base_ranked.shape
).astype(np.float32)

base_rr = align_old(
    1.0 / base_position,
    base_ranked
)

combined_aligned = align_old(
    combined,
    ids
)

v164_aligned = align_old(
    v164_scores,
    v164["candidates"]
)

ce_aligned = align_old(
    base["ce"],
    ids
)

retrieval_aligned = align_old(
    base["retrieval"],
    ids
)

def normalize_missing(x):

    x = np.asarray(
        x, dtype=np.float32
    ).copy()

    x[~np.isfinite(x)] = np.nan

    return x

def nan_zscore(x):

    x = normalize_missing(x)

    mask = np.isfinite(x)

    count = mask.sum(
        axis=1,
        keepdims=True
    ).clip(min=1)

    mean = np.where(
        mask, x, 0.0
    ).sum(
        axis=1,
        keepdims=True
    ) / count

    diff = np.where(
        mask,
        x - mean,
        0.0
    )

    std = np.sqrt(
        (diff ** 2).sum(
            axis=1,
            keepdims=True
        ) / count
    )

    return np.where(
        mask,
        diff / (std + 1e-8),
        np.nan
    ).astype(np.float32)

common = normalize_missing(
    expanded["common"]
)

old = normalize_missing(
    expanded["old"]
)

sem = normalize_missing(
    semantic["features"]
)

assert common.shape[:2] == (N, K)
assert old.shape[:2] == (N, K)
assert sem.shape[:2] == (N, K)

ce_available = semantic[
    "ce_available"
].astype(bool)

assert ce_available.shape == (N, K)

base_features = np.stack([
    base_rr,
    combined_aligned,
    v164_aligned,
    ce_aligned,
    retrieval_aligned,
    old_mask.astype(np.float32),
    ce_available.astype(np.float32)
], axis=2)

assert np.array_equal(
    dense["fields"],
    np.asarray([
        "full",
        "title_store",
        "features",
        "description"
    ])
)

product_rows = {
    int(pid): i
    for i, pid in enumerate(
        dense["product_ids"]
    )
}

query_rows = {
    int(g): i
    for i, g in enumerate(
        queries["groups"].reshape(-1)
    )
}

assert all(
    int(g) in query_rows
    for g in groups
)

dense_names = []

for field in dense["fields"]:

    for stat in [
        "mean",
        "max",
        "min",
        "top2",
        "std"
    ]:

        dense_names.append(
            f"{field}_{stat}"
        )

dense_names.extend([
    "best_field_mean",
    "best_field_max",
    "best_field_min",
    "cross_field_mean",
    "multiview_score",
    "title_available",
    "features_available",
    "description_available",
    "dense_available"
])

dense_path = OUT / "expanded_dense_features.npz"

if dense_path.exists():

    cache = load(dense_path)

    assert np.array_equal(
        cache["candidates"],
        candidates
    )

    assert np.array_equal(
        cache["global_indices"],
        groups
    )

    assert np.array_equal(
        cache["feature_names"],
        np.asarray(dense_names)
    )

    dense_features = cache["features"]

else:

    dense_features = np.full(
        (N, K, len(dense_names)),
        np.nan,
        dtype=np.float32
    )

    for i in range(N):

        qrow = query_rows[
            int(groups[i])
        ]

        qm = queries["available"][qrow]

        q = queries["vectors"][
            qrow, qm
        ].astype(np.float32)

        assert len(q) > 0

        q /= np.linalg.norm(
            q,
            axis=-1,
            keepdims=True
        ).clip(min=1e-8)

        selected_cols = []
        embedding_rows = []

        for j, pid in enumerate(
            candidates[i]
        ):

            if not valid[i, j]:
                continue

            r = product_rows.get(
                int(pid)
            )

            if r is not None:

                selected_cols.append(j)
                embedding_rows.append(r)

        dense_features[
            i, valid[i], -1
        ] = 0.0

        if not selected_cols:
            continue

        p = dense["embeddings"][
            embedding_rows
        ].astype(np.float32)

        p /= np.linalg.norm(
            p,
            axis=-1,
            keepdims=True
        ).clip(min=1e-8)

        available = dense["available"][
            embedding_rows
        ].astype(bool)

        similarity = np.einsum(
            "rh,cfh->crf",
            q,
            p
        )

        nr = len(q)
        columns = []

        for j in range(4):

            s = similarity[:, :, j]

            stats = [
                s.mean(axis=1),
                s.max(axis=1),
                s.min(axis=1),
                np.sort(
                    s, axis=1
                )[:, -min(2, nr):].mean(axis=1),
                s.std(axis=1)
            ]

            for value in stats:

                columns.append(
                    np.where(
                        available[:, j],
                        value,
                        np.nan
                    )
                )

        pm = available[:, 1:]

        field_similarity = np.where(
            pm[:, None, :],
            similarity[:, :, 1:],
            -np.inf
        )

        best = field_similarity.max(axis=2)

        best = np.where(
            np.isfinite(best),
            best,
            similarity[:, :, 0]
        )

        field_mean = (
            np.where(
                pm[:, None, :],
                similarity[:, :, 1:],
                0.0
            ).sum(axis=(1, 2))
            / (
                nr * pm.sum(axis=1)
            ).clip(min=1)
        )

        full = similarity[:, :, 0]

        multi = (
            0.5 * full
            + 0.5 * best
        )

        multi_score = (
            0.5 * multi.mean(axis=1)
            + 0.5 * multi.max(axis=1)
        )

        columns.extend([
            best.mean(axis=1),
            best.max(axis=1),
            best.min(axis=1),
            field_mean,
            multi_score,
            available[:, 1],
            available[:, 2],
            available[:, 3],
            np.ones(len(selected_cols))
        ])

        dense_features[
            i, selected_cols
        ] = np.column_stack(
            columns
        )

        if (i + 1) % 100 == 0:

            print(
                "Dense alignment:",
                i + 1,
                "/",
                N,
                flush=True
            )

    np.savez_compressed(
        dense_path,
        candidates=candidates,
        global_indices=groups,
        feature_names=np.asarray(
            dense_names
        ),
        features=dense_features
    )

dense_available = (
    dense_features[:, :, -1] == 1
)

print("\n===== CACHE COVERAGE =====")

print(json.dumps({
    "old_dense_coverage": float(
        dense_available[old_mask].mean()
    ),
    "new_dense_coverage": float(
        dense_available[new_mask].mean()
    ),
    "new_ce_coverage": float(
        ce_available[new_mask].mean()
    ),
    "new_gold_with_dense": int(
        (
            labels
            & new_mask
            & dense_available
        ).sum()
    ),
    "new_gold_with_ce": int(
        (
            labels
            & new_mask
            & ce_available
        ).sum()
    ),
    "new_gold_with_neither": int(
        (
            labels
            & new_mask
            & ~ce_available
            & ~dense_available
        ).sum()
    )
}, indent=2))

core = np.concatenate([
    common,
    old,
    sem,
    nan_zscore(sem),
    base_features
], axis=2)

full = np.concatenate([
    core,
    dense_features,
    nan_zscore(dense_features)
], axis=2)

matrices = {
    "expanded_core": core,
    "expanded_multiview": full
}

def evaluate(ranks):

    gain = (
        (baseline > 10)
        & (ranks <= 10)
    )

    loss = (
        (baseline <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [
                1, 5, 10, 20,
                30, 50, 100, 300, 500
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "new_gold_top10": int(
            (
                (ranks <= 10)
                & new_hit
            ).sum()
        )
    }

def ordered_candidates(scores):

    order = np.argsort(
        -np.where(
            valid,
            scores,
            -np.inf
        ),
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        candidates,
        order,
        axis=1
    )

    ranked_valid = np.take_along_axis(
        valid, order, axis=1
    )

    return np.where(
        ranked_valid,
        ranked,
        -1
    )

def train_oof(X, name):

    D = X.shape[2]

    pred = np.full(
        (N, K),
        -np.inf,
        dtype=np.float32
    )

    splitter = GroupKFold(
        n_splits=N_FOLDS
    )

    for fold, (tr, va) in enumerate(
        splitter.split(
            candidates,
            groups=gold
        ),
        1
    ):

        assert not np.intersect1d(
            gold[tr], gold[va]
        ).size

        train_rows = tr[
            labels[tr].any(axis=1)
        ]

        x = np.concatenate([
            X[i, valid[i]]
            for i in train_rows
        ], axis=0)

        y = np.concatenate([
            labels[i, valid[i]]
            for i in train_rows
        ]).astype(np.int32)

        sizes = valid[
            train_rows
        ].sum(axis=1)

        assert len(x) == sizes.sum()

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            lambdarank_truncation_level=13,
            label_gain=[0, 1],
            n_estimators=250,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=100,
            reg_alpha=1.0,
            reg_lambda=5.0,
            colsample_bytree=0.75,
            random_state=SEED,
            n_jobs=4,
            verbosity=-1
        )

        ranker.fit(
            x.reshape(-1, D),
            y,
            group=sizes.tolist()
        )

        for i in va:

            pred[i, valid[i]] = (
                ranker.predict(
                    X[i, valid[i]]
                )
            )

        ranker.booster_.save_model(
            str(
                OUT / f"{name}_fold{fold}.txt"
            )
        )

        print(json.dumps({
            "model": name,
            "fold": fold,
            "train_groups": len(train_rows),
            "features": D,
            "elapsed_seconds": round(
                time.perf_counter() - START,
                2
            )
        }), flush=True)

    assert np.isfinite(
        pred[valid]
    ).all()

    return pred

def promote(
    scores,
    swaps,
    margin,
    new_only
):

    ranked = np.full(
        (N, K),
        -1,
        dtype=np.int32
    )

    for i in range(N):

        row = base_ranked[i].tolist()

        existing = set(row)

        additions = [
            int(p)
            for p in candidates[i, valid[i]]
            if int(p) not in existing
        ]

        row.extend(additions)

        lookup = column_lookup[i]

        score_std = float(
            scores[i, valid[i]].std()
        )

        scale = max(score_std, 1e-8)

        for _ in range(swaps):

            incumbent_positions = list(
                range(5, 10)
            )

            weakest = min(
                incumbent_positions,
                key=lambda j: scores[
                    i, lookup[row[j]]
                ]
            )

            challengers = [
                j for j in range(10, len(row))
                if (
                    not new_only
                    or new_mask[
                        i, lookup[row[j]]
                    ]
                )
            ]

            if not challengers:
                break

            strongest = max(
                challengers,
                key=lambda j: scores[
                    i, lookup[row[j]]
                ]
            )

            delta = (
                scores[i, lookup[row[strongest]]]
                - scores[i, lookup[row[weakest]]]
            ) / scale

            if delta <= margin:
                break

            row[weakest], row[strongest] = (
                row[strongest],
                row[weakest]
            )

        ranked[i, :len(row)] = row

    return ranked

print("\n===== V167 BASELINE =====")

print(json.dumps(
    evaluate(baseline),
    indent=2
))

results = []
rank_bank = [baseline]
saved = {}

configs = [
    (1, 0.5, True),
    (1, 1.0, True),
    (2, 0.5, True),
    (1, 0.5, False),
    (2, 0.5, False)
]

for name, X in matrices.items():

    print("\n===== TRAINING:", name, "=====")

    pred = train_oof(X, name)

    ranked = ordered_candidates(pred)

    direct_ranks = ranks_of(ranked)

    report = {
        "model": name,
        "mode": "direct",
        **evaluate(direct_ranks)
    }

    results.append(report)
    rank_bank.append(direct_ranks)

    saved[f"{name}_scores"] = pred
    saved[f"{name}_direct_ranks"] = direct_ranks
    saved[f"{name}_direct_ranked"] = ranked

    print(json.dumps(report))

    for swaps, margin, new_only in configs:

        ranked = promote(
            pred,
            swaps,
            margin,
            new_only
        )

        ranks = ranks_of(ranked)

        tag = (
            f"{name}_s{swaps}"
            f"_m{margin}"
            f"_new{int(new_only)}"
        )

        report = {
            "model": name,
            "mode": "promotion",
            "swaps": swaps,
            "margin": margin,
            "new_only": new_only,
            **evaluate(ranks)
        }

        results.append(report)
        rank_bank.append(ranks)

        saved[f"{tag}_ranks"] = ranks
        saved[f"{tag}_ranked"] = ranked

        print(json.dumps(report))

previous_path = (
    O / "direct_pairwise_ce_v166/results.npz"
)

if not previous_path.exists():

    previous_path = (
        O / "residual_dense_v165/results.npz"
    )

previous = load(previous_path)

assert np.array_equal(
    previous["gold"].reshape(-1),
    gold
)

assert np.array_equal(
    previous["global_indices"].reshape(-1),
    groups
)

assert np.array_equal(
    previous["ids"], ids
)

old_oracle = previous["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

new_oracle = np.minimum(
    old_oracle,
    oracle
)

oracle_summary = {
    "previous_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_R10": float(
        (new_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (new_oracle <= 10)
        ).sum()
    )
}

results.sort(
    key=lambda x: x["R@10"],
    reverse=True
)

print("\n===== V167 FINAL COMPARISON =====")

for row in results:
    print(json.dumps(row))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    baseline_ranks=baseline,
    baseline_ranked=base_ranked,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    dense_available=dense_available,
    ce_available=ce_available,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(baseline),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Exploratory group OOF evaluation only.")
