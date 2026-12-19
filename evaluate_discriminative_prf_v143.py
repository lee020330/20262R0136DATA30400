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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/discriminative_prf_v143"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    ROOT
    / "outputs/independent_evidence_v121e2"
    / "fixed_holdout.npz"
)

V142 = (
    ROOT
    / "outputs/contrastive_rerank_v142"
    / "results.npz"
)

def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

catalog = load_json(ROOT / "data/catalog.json")
train = load_json(ROOT / "data/train_gold.json")
product_ids = load_json(ROOT / "outputs/product_ids.json")

d = np.load(SOURCE, allow_pickle=True)
v142 = np.load(V142, allow_pickle=True)

ids = d["ids"]
gold = d["gold"].reshape(-1)
mask = d["mask"].astype(bool)
global_indices = d["global_indices"].reshape(-1)

base = np.asarray(
    d["combined_scores"],
    dtype=np.float64
)

retrieval = np.asarray(
    d["retrieval"],
    dtype=np.float64
)

n, k = ids.shape

assert k >= 50
assert len(set(product_ids)) == len(product_ids)
assert np.array_equal(ids, v142["ids"])
assert np.array_equal(gold, v142["gold"])
assert np.array_equal(mask, v142["mask"])
assert mask.all(axis=1).all()
assert np.isfinite(base).all()
assert np.isfinite(retrieval).all()
assert ids.min() >= 0
assert ids.max() < len(product_ids)

print("===== DATA MAPPING VALIDATION =====")

mapping_ok = np.array([
    train[int(g)]["item_id"] == product_ids[int(y)]
    for g, y in zip(global_indices, gold)
])

print("Matched:", int(mapping_ok.sum()), "/", n)

if not mapping_ok.all():
    raise RuntimeError(
        "Holdout query mapping mismatch."
    )

def flatten_text(obj):

    if isinstance(obj, str):
        return obj

    if isinstance(obj, list):
        return " ".join(
            flatten_text(x) for x in obj
        )

    if isinstance(obj, dict):
        return " ".join(
            flatten_text(x)
            for x in obj.values()
        )

    if obj is None:
        return ""

    return str(obj)

def product_text(p):

    title = flatten_text(p.get("title", ""))
    store = flatten_text(p.get("store", ""))
    features = flatten_text(p.get("features", ""))
    description = flatten_text(p.get("description", ""))

    return " ".join([
        title,
        title,
        title,
        store,
        features,
        features,
        description
    ])

catalog_map = {
    p["item_id"]: p
    for p in catalog
}

assert all(
    p in catalog_map
    for p in product_ids
)

query_texts = []
review_texts = []
review_ranges = []

for g in global_indices:

    row = train[int(g)]

    reviews = [
        flatten_text(r.get("text", ""))
        for r in row["reviews"]
    ]

    if not reviews:
        reviews = [""]

    start = len(review_texts)
    review_texts.extend(reviews)
    end = len(review_texts)

    review_ranges.append((start, end))
    query_texts.append(" ".join(reviews))

CACHE = OUT / "tfidf_catalog.joblib"

if CACHE.exists():

    cached = joblib.load(CACHE)

    assert cached["product_ids"] == product_ids

    vectorizer = cached["vectorizer"]
    product_matrix = cached["matrix"]

    print("Loaded TF-IDF cache.")

else:

    documents = [
        product_text(catalog_map[p])
        for p in product_ids
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.65,
        max_features=250000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    print("Building catalog TF-IDF matrix...")

    product_matrix = vectorizer.fit_transform(
        documents
    ).tocsr()

    joblib.dump({
        "vectorizer": vectorizer,
        "matrix": product_matrix,
        "product_ids": product_ids
    }, CACHE, compress=3)

    del documents

query_matrix = vectorizer.transform(
    query_texts
).tocsr()

review_matrix = vectorizer.transform(
    review_texts
).tocsr()

print("Product matrix:", product_matrix.shape)
print("Query matrix:", query_matrix.shape)
print("Review matrix:", review_matrix.shape)

del catalog
del catalog_map
del train

def zscore(x, axis=-1):

    x = np.asarray(x, dtype=np.float64)

    return (
        x - x.mean(axis=axis, keepdims=True)
    ) / (
        x.std(axis=axis, keepdims=True) + 1e-8
    )

def rank_from_order(order):

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    valid = np.take_along_axis(
        mask, order, axis=1
    )

    hit = (
        (ranked == gold[:, None])
        & valid
    )

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        k + 1
    )

original_order = np.argsort(
    -base,
    axis=1,
    kind="stable"
)

top_idx = v142["top_idx"]

assert np.array_equal(
    top_idx,
    original_order[:, :top_idx.shape[1]]
)

top_base = np.take_along_axis(
    base,
    top_idx,
    axis=1
)

pointwise = v142["pointwise_oof"]

assert pointwise.shape == top_base.shape

v142_top_score = (
    0.25 * zscore(top_base)
    + 0.75 * zscore(pointwise)
)

protect = 5

local_order = np.argsort(
    -v142_top_score[:, protect:],
    axis=1,
    kind="stable"
) + protect

prefix = np.broadcast_to(
    np.arange(protect)[None, :],
    (n, protect)
)

local_order = np.concatenate(
    [prefix, local_order],
    axis=1
)

v142_top_order = np.take_along_axis(
    top_idx,
    local_order,
    axis=1
)

v142_order = np.concatenate([
    v142_top_order,
    original_order[:, top_idx.shape[1]:]
], axis=1)

base_ranks = rank_from_order(
    v142_order
)

print("\n===== REPRODUCED V142 BASELINE =====")
print("R@10:", np.mean(base_ranks <= 10))

if not np.isclose(
    np.mean(base_ranks <= 10),
    0.719
):
    raise RuntimeError(
        "V142 baseline could not be reproduced."
    )

base_position = np.argsort(
    v142_order,
    axis=1
)

retrieval_order = np.argsort(
    -retrieval,
    axis=1,
    kind="stable"
)

retrieval_position = np.argsort(
    retrieval_order,
    axis=1
)

position_score = -np.log1p(
    base_position.astype(np.float64)
)

position_z = zscore(position_score)

def loo_centroid_similarity(
    similarity,
    weights
):

    weights = np.asarray(
        weights,
        dtype=np.float64
    )

    total = weights.sum()

    numerator = (
        similarity @ weights
        - similarity.diagonal() * weights
    )

    denominator = total - weights

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-8
    )

signals = {
    "standard_prf": np.zeros((n, k)),
    "contrastive_prf": np.zeros((n, k)),
    "agreement_prf": np.zeros((n, k)),
    "review_anchored_prf": np.zeros((n, k)),
    "review_mean": np.zeros((n, k)),
    "review_max": np.zeros((n, k)),
    "review_consistency": np.zeros((n, k))
}

print("\n===== BUILDING PRF SIGNALS =====")

for i in range(n):

    candidate_matrix = product_matrix[
        ids[i]
    ]

    similarity = (
        candidate_matrix
        @ candidate_matrix.T
    ).toarray().astype(np.float64)

    query_similarity = (
        candidate_matrix
        @ query_matrix[i].T
    ).toarray().reshape(-1)

    start, end = review_ranges[i]

    per_review = (
        candidate_matrix
        @ review_matrix[start:end].T
    ).toarray().astype(np.float64)

    review_mean = per_review.mean(axis=1)
    review_max = per_review.max(axis=1)

    review_thresholds = np.maximum(
        np.quantile(
            per_review,
            0.75,
            axis=0
        ),
        1e-6
    )

    review_consistency = (
        per_review >= review_thresholds[None, :]
    ).mean(axis=1)

    signals["review_mean"][i] = review_mean
    signals["review_max"][i] = review_max
    signals["review_consistency"][i] = (
        review_consistency
    )

    order_i = v142_order[i]

    positive_idx = order_i[:5]
    negative_idx = order_i[10:30]

    positive_weights = np.zeros(k)
    positive_weights[positive_idx] = (
        1.0 / np.log2(np.arange(2, 7))
    )

    negative_weights = np.zeros(k)
    negative_weights[negative_idx] = 1.0

    standard = loo_centroid_similarity(
        similarity,
        positive_weights
    )

    negative = loo_centroid_similarity(
        similarity,
        negative_weights
    )

    signals["standard_prf"][i] = standard

    signals["contrastive_prf"][i] = (
        standard - 0.5 * negative
    )

    agreement_weights = np.zeros(k)

    for j in order_i[:10]:

        if retrieval_position[i, j] < 10:

            agreement_weights[j] = (
                1.0
                / np.sqrt(
                    (base_position[i, j] + 1)
                    * (retrieval_position[i, j] + 1)
                )
            )

    if np.count_nonzero(
        agreement_weights
    ) < 2:
        agreement_weights = (
            positive_weights.copy()
        )

    signals["agreement_prf"][i] = (
        loo_centroid_similarity(
            similarity,
            agreement_weights
        )
        - 0.5 * negative
    )

    anchor_weights = (
        agreement_weights
        * (
            0.05
            + query_similarity
            + review_mean
            + 0.25 * review_consistency
        )
    )

    anchored_positive = (
        loo_centroid_similarity(
            similarity,
            anchor_weights
        )
    )

    signals["review_anchored_prf"][i] = (
        anchored_positive
        - 0.5 * negative
    )

    if (i + 1) % 100 == 0:
        print("Processed:", i + 1, "/", n)

signal_names = list(signals)

normalized = {
    name: zscore(value)
    for name, value in signals.items()
}

def protected_order(
    score,
    protect_top=5,
    width=100
):

    candidates = v142_order[
        :, protect_top:width
    ]

    local_scores = np.take_along_axis(
        score,
        candidates,
        axis=1
    )

    local = np.argsort(
        -local_scores,
        axis=1,
        kind="stable"
    )

    reranked = np.take_along_axis(
        candidates,
        local,
        axis=1
    )

    return np.concatenate([
        v142_order[:, :protect_top],
        reranked,
        v142_order[:, width:]
    ], axis=1)

def metrics(ranks):

    gain = (
        (base_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (base_ranks <= 10)
        & (ranks > 10)
    )

    result = {
        f"R@{j}": float(np.mean(ranks <= j))
        for j in [1, 5, 10, 20, 30, 50, 100]
        if j <= k
    }

    result.update({
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(gain.sum() - loss.sum())
    })

    return result

results = []
rank_bank = [base_ranks]

configs = [{
    "mode": "baseline",
    "weight": 0,
    "width": k
}]

for name in signal_names:

    for weight in [
        0.05,
        0.10,
        0.20,
        0.35,
        0.50,
        0.75,
        1.00
    ]:

        score = (
            position_z
            + weight * normalized[name]
        )

        for width in [30, 50, k]:

            order = protected_order(
                score,
                protect_top=5,
                width=width
            )

            ranks = rank_from_order(order)

            config = {
                "mode": name,
                "weight": weight,
                "width": width
            }

            results.append({
                **config,
                **metrics(ranks)
            })

            rank_bank.append(ranks)
            configs.append(config)

all_ranks = np.column_stack(rank_bank)

results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

print("\n===== V143 BASELINE =====")
print(json.dumps(
    metrics(base_ranks),
    indent=2
))

print("\n===== BEST RESULT PER SIGNAL =====")

for name in signal_names:

    best = next(
        x for x in results
        if x["mode"] == name
    )

    print(json.dumps(best))

print("\n===== V143 TOP 15 TRIALS =====")

for row in results[:15]:
    print(json.dumps(row))

print("\n===== FIXED PRF CONTROL =====")

for name in [
    "standard_prf",
    "contrastive_prf",
    "agreement_prf",
    "review_anchored_prf"
]:

    row = next(
        x for x in results
        if x["mode"] == name
        and x["weight"] == 0.2
        and x["width"] == 50
    )

    print(json.dumps(row))

print("\n===== V143 CROSS-VALIDATED SELECTION =====")

splitter = GroupKFold(n_splits=5)

selected_ranks = base_ranks.copy()
selected_configs = []

for fold, (tr, va) in enumerate(
    splitter.split(
        ids,
        groups=global_indices
    ),
    1
):

    train_recall = (
        all_ranks[tr] <= 10
    ).mean(axis=0)

    best = int(np.argmax(train_recall))

    selected_ranks[va] = all_ranks[
        va, best
    ]

    selected_configs.append(configs[best])

    print(
        "Fold:",
        fold,
        configs[best],
        "Validation R@10:",
        round(
            np.mean(
                selected_ranks[va] <= 10
            ),
            4
        )
    )

cv_result = metrics(selected_ranks)

print(json.dumps(
    cv_result,
    indent=2
))

print("\n===== V143 DIAGNOSTIC ORACLE =====")

oracle_ranks = all_ranks.min(axis=1)

oracle_result = metrics(oracle_ranks)

print(json.dumps(
    oracle_result,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    mask=mask,
    global_indices=global_indices,
    base_ranks=base_ranks,
    base_order=v142_order,
    cv_ranks=selected_ranks,
    oracle_ranks=oracle_ranks,
    all_ranks=all_ranks,
    signal_names=np.asarray(signal_names),
    signal_matrix=np.stack([
        signals[name]
        for name in signal_names
    ], axis=2),
    configs_json=np.asarray([
        json.dumps(c) for c in configs
    ])
)

summary = {
    "baseline": metrics(base_ranks),
    "cv_selection": cv_result,
    "oracle": oracle_result,
    "selected_configs": selected_configs,
    "trials": results
}

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

print("\nSaved:", OUT)
print("Development validation only.")
print("Independent evaluation is required.")
