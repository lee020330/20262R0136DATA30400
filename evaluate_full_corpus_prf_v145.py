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
from scipy import sparse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/full_corpus_prf_v145"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = (
    ROOT
    / "outputs/independent_evidence_v121e2"
    / "fixed_holdout.npz"
)

CACHE = (
    ROOT
    / "outputs/discriminative_prf_v143"
    / "tfidf_catalog.joblib"
)

V143 = (
    ROOT
    / "outputs/discriminative_prf_v143"
    / "results.npz"
)

def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

d = np.load(SOURCE, allow_pickle=True)
previous = np.load(V143, allow_pickle=True)

cached = joblib.load(CACHE)

vectorizer = cached["vectorizer"]
products = cached["matrix"].tocsr()
product_ids = cached["product_ids"]

train = load_json(ROOT / "data/train_gold.json")

ids = d["ids"]
gold = d["gold"].reshape(-1)
mask = d["mask"].astype(bool)
groups = d["global_indices"].reshape(-1)

base = np.asarray(
    d["combined_scores"],
    dtype=np.float64
)

retrieval = np.asarray(
    d["retrieval"],
    dtype=np.float64
)

n, k = ids.shape
N = products.shape[0]
TOP = 500

assert len(product_ids) == N
assert mask.all()
assert np.isfinite(base).all()
assert np.isfinite(retrieval).all()
assert np.array_equal(ids, previous["ids"])
assert np.array_equal(gold, previous["gold"])
assert np.array_equal(mask, previous["mask"])
assert np.array_equal(
    groups, previous["global_indices"]
)

for i, g in enumerate(groups):
    assert (
        train[int(g)]["item_id"]
        == product_ids[int(gold[i])]
    )

print("===== V145 DATA STATUS =====")
print("Queries:", n)
print("Products:", N)
print("Vocabulary:", products.shape[1])
print("Existing candidates:", k)

base_order = np.argsort(
    -base, axis=1, kind="stable"
)

retrieval_order = np.argsort(
    -retrieval, axis=1, kind="stable"
)

retrieval_rank = np.argsort(
    retrieval_order, axis=1
)

v142_order = previous["base_order"]

def normalize_vector(x):
    x = x.tocsr()

    norm = np.sqrt(
        float(x.multiply(x).sum())
    )

    if norm > 1e-12:
        x = x / norm

    return x.tocsr()

def weighted_centroid(matrix, weights):
    weights = np.asarray(
        weights, dtype=np.float32
    )

    weights = weights / max(
        float(weights.sum()), 1e-8
    )

    return (
        sparse.csr_matrix(weights[None, :])
        @ matrix
    ).tocsr()

def top_indices(scores, width=TOP):
    width = min(width, len(scores))

    order = np.argsort(
        -scores,
        kind="stable"
    )

    return order[:width]

def max_normalize(scores):
    scores = np.asarray(
        scores, dtype=np.float64
    )

    return scores / max(
        float(np.max(np.abs(scores))),
        1e-8
    )

def full_scores(query):
    return (
        products @ query.T
    ).toarray().reshape(-1)

def positive_part(x):
    x = x.tocsr(copy=True)
    x.data = np.maximum(x.data, 0)
    x.eliminate_zeros()
    return x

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

predictions = {
    mode: np.full(
        (n, TOP),
        -1,
        dtype=np.int32
    )
    for mode in modes
}

prediction_scores = {
    mode: np.zeros(
        (n, TOP),
        dtype=np.float32
    )
    for mode in modes
}

old_ids = np.take_along_axis(
    ids, base_order, axis=1
)

old_hit = (
    (ids == gold[:, None]) & mask
).any(axis=1)

print("\n===== FULL CORPUS RETRIEVAL =====")

for i, g in enumerate(groups):

    row = train[int(g)]

    reviews = [
        str(r.get("text", "") or "")
        for r in row["reviews"]
    ]

    reviews = [
        r for r in reviews
        if r.strip()
    ]

    if not reviews:
        reviews = [""]

    query = vectorizer.transform([
        " ".join(reviews)
    ]).tocsr()

    review_vectors = vectorizer.transform(
        reviews
    ).tocsr()

    concat_scores = full_scores(query)

    per_review = (
        products @ review_vectors.T
    ).toarray()

    valid_reviews = (
        review_vectors.getnnz(axis=1) > 0
    )

    if valid_reviews.any():
        per_review = per_review[:, valid_reviews]
        review_vectors = review_vectors[valid_reviews]
    else:
        per_review = np.zeros(
            (N, 1), dtype=np.float32
        )
        review_vectors = review_vectors[:1]

    review_mean = per_review.mean(axis=1)
    review_max = per_review.max(axis=1)

    rrf = np.zeros(N, dtype=np.float64)
    idf_rrf = np.zeros(N, dtype=np.float64)

    review_information = []

    for j in range(review_vectors.shape[0]):

        terms = review_vectors[j].indices

        information = (
            float(
                vectorizer.idf_[terms].mean()
            )
            if len(terms)
            else 0.0
        )

        review_information.append(information)

    review_information = np.asarray(
        review_information
    )

    if review_information.sum() <= 0:
        review_information[:] = 1

    review_weights = (
        review_information
        / review_information.sum()
    )

    for j in range(per_review.shape[1]):

        col = per_review[:, j]

        top = top_indices(col, width=1000)
        top = top[col[top] > 0]

        contribution = (
            1.0
            / (60 + np.arange(1, len(top) + 1))
        )

        rrf[top] += contribution

        idf_rrf[top] += (
            review_weights[j] * contribution
        )

    positives = [
        j for j in base_order[i, :10]
        if retrieval_rank[i, j] < 10
    ]

    if len(positives) < 2:
        positives = list(
            base_order[i, :5]
        )

    positive_ids = ids[
        i, np.asarray(positives)
    ]

    negative_ids = ids[
        i, base_order[i, 10:30]
    ]

    positive_matrix = products[positive_ids]
    negative_matrix = products[negative_ids]

    positive_weights = (
        0.05 + concat_scores[positive_ids]
    )

    positive_centroid = weighted_centroid(
        positive_matrix,
        positive_weights
    )

    negative_centroid = weighted_centroid(
        negative_matrix,
        np.ones(len(negative_ids))
    )

    anchored_query = normalize_vector(
        query + 0.25 * positive_centroid
    )

    contrastive_feedback = positive_part(
        positive_centroid
        - 0.5 * negative_centroid
    )

    contrastive_query = normalize_vector(
        query
        + 0.25 * contrastive_feedback
    )

    anchored_scores = full_scores(
        anchored_query
    )

    contrastive_scores = full_scores(
        contrastive_query
    )

    hybrid_scores = (
        0.30 * max_normalize(concat_scores)
        + 0.15 * max_normalize(review_mean)
        + 0.15 * max_normalize(review_max)
        + 0.20 * max_normalize(idf_rrf)
        + 0.20 * max_normalize(contrastive_scores)
    )

    score_bank = {
        "concat_tfidf": concat_scores,
        "review_mean": review_mean,
        "review_max": review_max,
        "review_rrf": rrf,
        "review_idf_rrf": idf_rrf,
        "anchored_prf": anchored_scores,
        "contrastive_prf": contrastive_scores,
        "hybrid": hybrid_scores
    }

    for mode, scores in score_bank.items():

        top = top_indices(scores)

        predictions[mode][i] = top

        prediction_scores[mode][i] = (
            scores[top]
        )

    if (i + 1) % 100 == 0:
        print("Processed:", i + 1, "/", n)

def get_ranks(pred):
    hits = pred == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        N + 1
    )

def metrics(ranks):
    return {
        f"R@{j}": float(np.mean(ranks <= j))
        for j in [10, 20, 50, 100, 200, 300, 500]
    }

print("\n===== INDIVIDUAL RETRIEVAL RESULTS =====")

individual = {}

for mode, pred in predictions.items():

    ranks = get_ranks(pred)

    result = metrics(ranks)

    result["missing_recovered_at100"] = int(
        ((~old_hit) & (ranks <= 100)).sum()
    )

    result["missing_recovered_at300"] = int(
        ((~old_hit) & (ranks <= 300)).sum()
    )

    individual[mode] = result

    print(
        mode,
        json.dumps(result)
    )

def preserved_union(original, added, width):
    seen = set()
    merged = []

    for value in np.concatenate([
        original, added
    ]):
        value = int(value)

        if value not in seen:
            seen.add(value)
            merged.append(value)

        if len(merged) >= width:
            break

    return np.asarray(
        merged, dtype=np.int32
    )

print("\n===== PRESERVED TOP100 UNION =====")

union_results = {}

union_candidates = {}

for mode, pred in predictions.items():

    union_results[mode] = {}

    for width in [200, 300, 500]:

        merged = np.stack([
            preserved_union(
                old_ids[i],
                pred[i],
                width
            )
            for i in range(n)
        ])

        ranks = get_ranks(merged)

        hit = ranks <= width

        result = {
            "candidate_recall": float(hit.mean()),
            "recovered_missing": int(
                ((~old_hit) & hit).sum()
            ),
            "lost_original": int(
                (old_hit & (~hit)).sum()
            )
        }

        union_results[mode][str(width)] = result

        if width == 300:
            union_candidates[mode] = merged

        print(
            mode,
            "width:", width,
            json.dumps(result)
        )

print("\n===== MULTI-SOURCE UNION =====")

multi_candidates = {}

multi_results = {}

for width in [200, 300, 500]:

    merged_rows = []

    for i in range(n):

        fusion = np.zeros(
            N, dtype=np.float64
        )

        for mode in modes:

            p = predictions[mode][i]

            fusion[p] += (
                1.0
                / (
                    60
                    + np.arange(1, TOP + 1)
                )
            )

        added = top_indices(
            fusion, width=TOP
        )

        merged = preserved_union(
            old_ids[i],
            added,
            width
        )

        merged_rows.append(merged)

    merged = np.stack(merged_rows)

    ranks = get_ranks(merged)
    hit = ranks <= width

    result = {
        "candidate_recall": float(hit.mean()),
        "recovered_missing": int(
            ((~old_hit) & hit).sum()
        ),
        "lost_original": int(
            (old_hit & (~hit)).sum()
        )
    }

    multi_candidates[width] = merged
    multi_results[str(width)] = result

    print(
        "width:", width,
        json.dumps(result)
    )

print("\n===== MISSING CASE ORACLE =====")

oracle = old_hit.copy()

for pred in predictions.values():

    oracle |= (
        pred == gold[:, None]
    ).any(axis=1)

oracle_result = {
    "original_candidate_recall": float(
        old_hit.mean()
    ),
    "oracle_candidate_recall": float(
        oracle.mean()
    ),
    "original_missing": int(
        (~old_hit).sum()
    ),
    "recoverable_missing": int(
        ((~old_hit) & oracle).sum()
    ),
    "still_missing": int(
        (~oracle).sum()
    )
}

print(json.dumps(
    oracle_result,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    mask=mask,
    global_indices=groups,
    old_hit=old_hit,
    old_candidates=old_ids,
    v142_order=v142_order,
    union200=multi_candidates[200],
    union300=multi_candidates[300],
    union500=multi_candidates[500],
    **{
        f"pred_{mode}": pred
        for mode, pred in predictions.items()
    },
    **{
        f"score_{mode}": scores
        for mode, scores
        in prediction_scores.items()
    },
    **{
        f"union300_{mode}": candidates
        for mode, candidates
        in union_candidates.items()
    }
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "individual": individual,
        "preserved_union": union_results,
        "multi_source_union": multi_results,
        "oracle": oracle_result
    }, f, indent=2)

print("\nSaved:", OUT)
print("Candidate retrieval experiment.")
print("Expanded reranking is not performed.")
