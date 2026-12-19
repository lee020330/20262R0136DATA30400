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
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/expanded_ranker_v146b"
OUT.mkdir(parents=True, exist_ok=True)

d = np.load(
    ROOT / "outputs/independent_evidence_v121e2/fixed_holdout.npz",
    allow_pickle=True
)

v143 = np.load(
    ROOT / "outputs/discriminative_prf_v143/results.npz",
    allow_pickle=True
)

v145 = np.load(
    ROOT / "outputs/full_corpus_prf_v145/results.npz",
    allow_pickle=True
)

with open(
    ROOT / "data/train_gold.json",
    encoding="utf-8-sig"
) as f:
    train = json.load(f)

cached = joblib.load(
    ROOT / "outputs/discriminative_prf_v143/tfidf_catalog.joblib"
)

products = cached["matrix"].tocsr()
vectorizer = cached["vectorizer"]
product_ids = cached["product_ids"]

ids = d["ids"]
gold = d["gold"].reshape(-1)
groups = d["global_indices"].reshape(-1)
mask = d["mask"].astype(bool)

n, old_k = ids.shape
N = products.shape[0]
WIDTH = 500

assert mask.all()
assert np.array_equal(ids, v145["ids"])
assert np.array_equal(ids, v143["ids"])
assert np.array_equal(gold, v145["gold"])
assert np.array_equal(gold, v143["gold"])
assert np.array_equal(groups, v145["global_indices"])
assert np.array_equal(groups, v143["global_indices"])
assert np.array_equal(mask, v145["mask"])

for i, g in enumerate(groups):
    assert (
        train[int(g)]["item_id"]
        == product_ids[int(gold[i])]
    )

v142_order = v143["base_order"]

base_ids = np.take_along_axis(
    ids, v142_order, axis=1
)

base_scores = np.asarray(
    d["combined_scores"], dtype=np.float64
)

ce_scores = np.asarray(
    d["ce"], dtype=np.float64
)

retrieval_scores = np.asarray(
    d["retrieval"], dtype=np.float64
)

anchor_predictions = v145["pred_anchored_prf"]

def unique_union(a, b, width):
    seen = set()
    result = []

    for x in np.concatenate([a, b]):
        x = int(x)

        if x < 0 or x >= N:
            continue

        if x not in seen:
            seen.add(x)
            result.append(x)

        if len(result) == width:
            break

    if len(result) != width:
        raise RuntimeError(
            "Insufficient unique candidates."
        )

    return result

candidates = np.asarray([
    unique_union(
        base_ids[i],
        anchor_predictions[i],
        WIDTH
    )
    for i in range(n)
], dtype=np.int32)

assert np.array_equal(
    candidates[:, :old_k],
    base_ids
)

labels = (
    candidates == gold[:, None]
).astype(np.int32)

def ranks_of(ranked_ids):
    hits = ranked_ids == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        N + 1
    )

base_ranks = ranks_of(base_ids)

print("===== V146 DATA STATUS =====")
print("Queries:", n)
print("Candidates:", candidates.shape)
print("V142 R@10:", np.mean(base_ranks <= 10))
print(
    "Candidate R@300:",
    np.mean(labels[:, :300].any(axis=1))
)
print(
    "Candidate R@500:",
    np.mean(labels.any(axis=1))
)

assert np.isclose(
    np.mean(base_ranks <= 10), 0.719
)

modes = [
    "concat_tfidf",
    "review_mean",
    "review_max",
    "review_rrf",
    "review_idf_rrf",
    "anchored_prf",
    "contrastive_prf",
    "hybrid"
]

common_names = [
    "query_similarity",
    "review_mean",
    "review_max",
    "review_min",
    "review_std",
    "review_top2_mean",
    "review_median",
    "review_positive_fraction",
    "review_high_fraction",
    "positive_feedback_loo",
    "negative_feedback_loo",
    "contrastive_feedback_loo"
]

for mode in modes:
    common_names.extend([
        mode + "_rank_score",
        mode + "_present",
        mode + "_retrieval_score"
    ])

common_names.extend([
    "source_rr_sum",
    "source_count",
    "source_best_rr"
])

old_names = [
    "old_candidate",
    "old_combined_z",
    "old_ce_z",
    "old_retrieval_z",
    "old_combined_rr",
    "old_retrieval_rr"
]

def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    return (
        x - x.mean()
    ) / (
        x.std() + 1e-8
    )

def normalize_features(x):
    mean = x.mean(
        axis=1, keepdims=True
    )

    std = x.std(
        axis=1, keepdims=True
    )

    return np.clip(
        (x - mean) / (std + 1e-8),
        -10,
        10
    )

def lookup_scores(candidate_ids, source_ids, source_scores):

    lookup = {
        int(item): (
            rank + 1,
            float(score)
        )
        for rank, (item, score)
        in enumerate(zip(
            source_ids,
            source_scores
        ))
        if item >= 0
    }

    ranks = np.zeros(
        len(candidate_ids),
        dtype=np.float32
    )

    scores = np.zeros_like(ranks)
    present = np.zeros_like(ranks)

    for j, item in enumerate(candidate_ids):

        value = lookup.get(int(item))

        if value is not None:

            rank, score = value

            ranks[j] = 1.0 / rank
            scores[j] = score
            present[j] = 1.0

    return ranks, present, scores

def loo_feedback(
    candidate_matrix,
    candidate_ids,
    feedback_ids,
    weights
):

    weights = np.asarray(
        weights, dtype=np.float64
    )

    similarity = (
        candidate_matrix
        @ products[feedback_ids].T
    ).toarray().astype(np.float64)

    equal = (
        candidate_ids[:, None]
        == feedback_ids[None, :]
    )

    valid_weights = (
        (~equal)
        * weights[None, :]
    )

    numerator = (
        similarity * valid_weights
    ).sum(axis=1)

    denominator = valid_weights.sum(axis=1)

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-8
    )

CACHE = OUT / "expanded_features.npz"

if CACHE.exists():

    with np.load(CACHE) as cached_features:

        assert np.array_equal(
            cached_features["candidates"],
            candidates
        )

        assert np.array_equal(
            cached_features["global_indices"],
            groups
        )

        assert list(
            cached_features["common_names"]
        ) == common_names

        assert list(
            cached_features["old_names"]
        ) == old_names

        common = cached_features["common"]
        old = cached_features["old"]

    print("Loaded expanded feature cache.")

else:

    common = np.zeros(
        (n, WIDTH, len(common_names)),
        dtype=np.float32
    )

    old = np.full(
        (n, WIDTH, len(old_names)),
        np.nan,
        dtype=np.float32
    )

    for i, g in enumerate(groups):

        candidate_ids = candidates[i]

        matrix = products[candidate_ids]

        reviews = [
            str(r.get("text", "") or "")
            for r in train[int(g)]["reviews"]
        ]

        reviews = [
            r for r in reviews
            if r.strip()
        ] or [""]

        q = vectorizer.transform([
            " ".join(reviews)
        ]).tocsr()

        rv = vectorizer.transform(
            reviews
        ).tocsr()

        qsim = (
            matrix @ q.T
        ).toarray().reshape(-1)

        rsim = (
            matrix @ rv.T
        ).toarray()

        valid_review = rv.getnnz(axis=1) > 0

        if valid_review.any():
            rsim = rsim[:, valid_review]
        else:
            rsim = np.zeros(
                (WIDTH, 1),
                dtype=np.float32
            )

        sorted_review = np.sort(
            rsim, axis=1
        )

        top2 = sorted_review[
            :, -min(2, rsim.shape[1]):
        ].mean(axis=1)

        threshold = np.maximum(
            np.quantile(
                rsim, 0.75, axis=0
            ),
            1e-6
        )

        combined_order = np.argsort(
            -base_scores[i],
            kind="stable"
        )

        retrieval_order = np.argsort(
            -retrieval_scores[i],
            kind="stable"
        )

        retrieval_top10 = set(
            retrieval_order[:10].tolist()
        )

        positive_cols = [
            j for j in combined_order[:10]
            if j in retrieval_top10
        ]

        if len(positive_cols) < 2:
            positive_cols = list(
                combined_order[:5]
            )

        pos_ids = ids[
            i, np.asarray(positive_cols)
        ]

        neg_ids = ids[
            i, combined_order[10:30]
        ]

        positive_weights = (
            0.05
            + (
                products[pos_ids] @ q.T
            ).toarray().reshape(-1)
        )

        positive = loo_feedback(
            matrix,
            candidate_ids,
            pos_ids,
            positive_weights
        )

        negative = loo_feedback(
            matrix,
            candidate_ids,
            neg_ids,
            np.ones(len(neg_ids))
        )

        columns = [
            qsim,
            rsim.mean(axis=1),
            rsim.max(axis=1),
            rsim.min(axis=1),
            rsim.std(axis=1),
            top2,
            np.median(rsim, axis=1),
            (rsim > 0).mean(axis=1),
            (
                rsim >= threshold[None, :]
            ).mean(axis=1),
            positive,
            negative,
            positive - 0.5 * negative
        ]

        rr_bank = []
        presence_bank = []

        for mode in modes:

            rr, present, score = lookup_scores(
                candidate_ids,
                v145["pred_" + mode][i],
                v145["score_" + mode][i]
            )

            columns.extend([
                rr,
                present,
                score
            ])

            rr_bank.append(rr)
            presence_bank.append(present)

        rr_bank = np.stack(
            rr_bank, axis=1
        )

        presence_bank = np.stack(
            presence_bank, axis=1
        )

        columns.extend([
            rr_bank.sum(axis=1),
            presence_bank.sum(axis=1),
            rr_bank.max(axis=1)
        ])

        common[i] = np.column_stack(
            columns
        )

        old[i, :, 0] = 0.0

        old_lookup = {
            int(item): j
            for j, item in enumerate(ids[i])
        }

        combined_rank = np.argsort(
            combined_order
        ) + 1

        retrieval_rank = np.argsort(
            retrieval_order
        ) + 1

        bz = zscore(base_scores[i])
        cz = zscore(ce_scores[i])
        rz = zscore(retrieval_scores[i])

        for j, item in enumerate(
            candidate_ids[:old_k]
        ):

            p = old_lookup[int(item)]

            old[i, j] = [
                1.0,
                bz[p],
                cz[p],
                rz[p],
                1.0 / combined_rank[p],
                1.0 / retrieval_rank[p]
            ]

        if (i + 1) % 100 == 0:
            print(
                "Features:",
                i + 1,
                "/",
                n
            )

    common = np.nan_to_num(
        common,
        nan=0,
        posinf=0,
        neginf=0
    )

    np.savez_compressed(
        CACHE,
        candidates=candidates,
        global_indices=groups,
        common=common,
        old=old,
        common_names=np.asarray(
            common_names
        ),
        old_names=np.asarray(old_names)
    )

common_z = normalize_features(
    common
)

X_common = np.concatenate([
    common,
    common_z
], axis=2).astype(np.float32)

X_hybrid = np.concatenate([
    X_common,
    old
], axis=2).astype(np.float32)

feature_names = {
    "common": (
        common_names
        + [x + "_z" for x in common_names]
    ),
    "hybrid": (
        common_names
        + [x + "_z" for x in common_names]
        + old_names
    )
}

print("\n===== FEATURE STATUS =====")
print("Common:", X_common.shape)
print("Hybrid:", X_hybrid.shape)

matrices = {
    "common": X_common,
    "hybrid": X_hybrid
}

splitter = GroupKFold(n_splits=5)

folds = list(
    splitter.split(
        candidates,
        groups=gold
    )
)

def train_ranker(matrix, train_rows, width):

    valid_rows = train_rows[
        labels[
            train_rows, :width
        ].any(axis=1)
    ]

    x = matrix[
        valid_rows, :width
    ].reshape(
        -1, matrix.shape[2]
    )

    y = labels[
        valid_rows, :width
    ].reshape(-1)

    group_sizes = np.full(
        len(valid_rows),
        width,
        dtype=np.int32
    )

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=250,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=80,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        x,
        y,
        group=group_sizes
    )

    return model

configs = [
    ("common", 300),
    ("common", 500),
    ("hybrid", 300),
    ("hybrid", 500)
]

oof = {}
importance = {}

for mode, width in configs:

    name = f"{mode}_{width}"

    matrix = matrices[mode]

    predictions = np.zeros(
        (n, width),
        dtype=np.float32
    )

    imp = np.zeros(
        matrix.shape[2],
        dtype=np.float64
    )

    for fold, (tr, va) in enumerate(
        folds, 1
    ):

        model = train_ranker(
            matrix,
            tr,
            width
        )

        predictions[va] = model.predict(
            matrix[
                va, :width
            ].reshape(
                -1, matrix.shape[2]
            )
        ).reshape(len(va), width)

        imp += (
            model.booster_
            .feature_importance(
                importance_type="gain"
            )
        )

        print(
            "Mode:", name,
            "Fold:", fold
        )

    oof[name] = predictions
    importance[name] = imp

def protected_rank(
    score,
    width,
    protect=5
):

    local = np.argsort(
        -score[:, protect:width],
        axis=1,
        kind="stable"
    ) + protect

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (n, protect)
    )

    order = np.concatenate([
        prefix,
        local
    ], axis=1)

    ranked = np.take_along_axis(
        candidates,
        order,
        axis=1
    )

    return ranked

old_hit = (
    base_ids == gold[:, None]
).any(axis=1)

def evaluate(ranked):

    ranks = ranks_of(ranked)

    gain = (
        (base_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (base_ranks <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{k}": float(
                np.mean(ranks <= k)
            )
            for k in [1, 5, 10, 20, 30, 50, 100]
            if k <= ranked.shape[1]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "new_candidate_top10": int(
            (
                (~old_hit)
                & (ranks <= 10)
            ).sum()
        ),
        "new_candidate_top50": int(
            (
                (~old_hit)
                & (ranks <= 50)
            ).sum()
        )
    }

print("\n===== V142 BASELINE =====")
print(json.dumps(
    evaluate(base_ids),
    indent=2
))

results = []
rank_bank = [base_ranks]

for name, pred in oof.items():

    width = pred.shape[1]

    for evaluation_width in [100, width]:

        for protect in [0, 5]:

            ranked = protected_rank(
                pred,
                evaluation_width,
                protect
            )

            result = {
                "model": name,
                "evaluation_width": evaluation_width,
                "protect_top": protect,
                **evaluate(ranked)
            }

            results.append(result)

            rank_bank.append(
                ranks_of(ranked)
            )

            print(json.dumps(result))

results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

print("\n===== V146 BEST RESULTS =====")

for row in results:
    print(json.dumps(row))

print("\n===== EXPANDED VS RESTRICTED =====")

for name, pred in oof.items():

    restricted = evaluate(
        protected_rank(pred, 100, 5)
    )

    expanded = evaluate(
        protected_rank(
            pred, pred.shape[1], 5
        )
    )

    print(
        name,
        json.dumps({
            "restricted_R10": restricted["R@10"],
            "expanded_R10": expanded["R@10"],
            "new_top10": expanded[
                "new_candidate_top10"
            ],
            "new_top50": expanded[
                "new_candidate_top50"
            ]
        })
    )

print("\n===== FEATURE IMPORTANCE =====")

for name, imp in importance.items():

    mode = name.rsplit("_", 1)[0]

    fn = feature_names[mode]

    print("\nMODEL:", name)

    for j in np.argsort(-imp)[:15]:

        print(
            fn[j],
            round(float(imp[j]), 4)
        )

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

oracle_result = {
    f"R@{k}": float(
        np.mean(oracle <= k)
    )
    for k in [1, 5, 10, 20, 50, 100]
}

print("\n===== V146 DIAGNOSTIC ORACLE =====")

print(json.dumps(
    oracle_result,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    base_ranks=base_ranks,
    oracle_ranks=oracle,
    **{
        f"oof_{name}": pred
        for name, pred in oof.items()
    }
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(base_ids),
        "results": results,
        "oracle": oracle_result
    }, f, indent=2)

print("\nSaved:", OUT)
print("CPU exploratory expanded ranking.")
print("Independent validation required.")
