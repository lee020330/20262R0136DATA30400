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
import re
import numpy as np
import joblib
import lightgbm as lgb
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "discriminative_phrase_v151"
OUT.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {key: d[key] for key in d.files}

train = load_json(
    ROOT / "data/train_gold.json"
)

catalog = load_json(
    ROOT / "data/catalog.json"
)

cached = joblib.load(
    O / "discriminative_prf_v143/tfidf_catalog.joblib"
)

vectorizer = cached["vectorizer"]
products = cached["matrix"].tocsr()
product_ids = list(cached["product_ids"])

catalog_map = {
    str(row["item_id"]): row
    for row in catalog
}

assert len(product_ids) == products.shape[0]
assert all(
    str(x) in catalog_map
    for x in product_ids
)

tune = load_npz(
    O / "independent_evidence_v121d2/tune_features.npz"
)

holdout = load_npz(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

assert np.array_equal(
    tune["feature_names"],
    holdout["feature_names"]
)

assert not (
    set(tune["global_indices"].tolist())
    & set(holdout["global_indices"].tolist())
)

for d in [tune, holdout]:

    assert d["mask"].all()

    for g, y in zip(
        d["global_indices"],
        d["gold"]
    ):
        assert (
            str(train[int(g)]["item_id"])
            == str(product_ids[int(y)])
        )

print("===== V151 DATA STATUS =====")
print("Tune:", tune["ids"].shape)
print("Holdout:", holdout["ids"].shape)
print("Shared query count:", 0)

print(
    "Shared gold products:",
    len(
        set(tune["gold"].tolist())
        & set(holdout["gold"].tolist())
    )
)

def flatten(x):

    if x is None:
        return ""

    if isinstance(x, dict):
        return " ".join(
            flatten(v)
            for v in x.values()
        )

    if isinstance(x, (list, tuple)):
        return " ".join(
            flatten(v)
            for v in x
        )

    return str(x)

def split_phrases(
    text,
    max_parts=8,
    chunk_size=40
):

    text = re.sub(
        r"\s+",
        " ",
        str(text)
    ).strip()

    if not text:
        return []

    parts = re.split(
        r"(?<=[.!?;])\s+",
        text
    )

    result = []

    for part in parts:

        words = part.split()

        if len(words) < 4:
            continue

        for start in range(
            0,
            len(words),
            chunk_size
        ):

            chunk = words[
                start:start + chunk_size
            ]

            if len(chunk) >= 4:

                result.append(
                    " ".join(chunk)
                )

    if not result:
        result = [text]

    if len(result) > max_parts:

        indices = np.linspace(
            0,
            len(result) - 1,
            max_parts
        ).round().astype(int)

        result = [
            result[i]
            for i in indices
        ]

    return result

def product_segments(row):

    segments = []

    title = flatten(
        row.get("title")
    ).strip()

    store = flatten(
        row.get("store")
    ).strip()

    if title:
        segments.append(title)

    if store:
        segments.append(store)

    features = row.get("features", [])

    if not isinstance(features, list):
        features = [features]

    for feature in features[:8]:

        segments.extend(
            split_phrases(
                flatten(feature),
                max_parts=2,
                chunk_size=35
            )
        )

    segments.extend(
        split_phrases(
            flatten(row.get("description")),
            max_parts=6,
            chunk_size=40
        )
    )

    return segments or [""]

product_text_cache = [
    product_segments(
        catalog_map[str(pid)]
    )
    for pid in product_ids
]

def review_phrases(reviews):

    parts = []
    owners = []

    for r, review in enumerate(reviews):

        text = flatten(
            review.get("text", "")
        )

        chunks = split_phrases(
            text,
            max_parts=5,
            chunk_size=32
        )

        for chunk in chunks:

            parts.append(chunk)
            owners.append(r)

    if not parts:
        return [""], np.array([0])

    return parts, np.asarray(owners)

stat_names = [
    "phrase_mean",
    "phrase_max",
    "phrase_min",
    "phrase_median",
    "phrase_q25",
    "phrase_coverage",
    "review_mean",
    "review_min",
    "review_max",
    "review_std",
    "review_top2",
    "relative_phrase_mean",
    "relative_phrase_max",
    "relative_win_fraction"
]

feature_names = (
    ["global_" + x for x in stat_names]
    + ["local_" + x for x in stat_names]
)

def alignment_statistics(
    alignment,
    owners
):

    reviews = np.stack([
        alignment[:, owners == r].mean(axis=1)
        for r in np.unique(owners)
    ], axis=1)

    relative_threshold = np.quantile(
        alignment,
        0.9,
        axis=0,
        keepdims=True
    )

    relative = (
        alignment - relative_threshold
    )

    coverage_threshold = np.maximum(
        0.10,
        0.5 * alignment.max(
            axis=0,
            keepdims=True
        )
    )

    sorted_reviews = np.sort(
        reviews,
        axis=1
    )

    return np.column_stack([
        alignment.mean(axis=1),
        alignment.max(axis=1),
        alignment.min(axis=1),
        np.median(alignment, axis=1),
        np.quantile(
            alignment, 0.25, axis=1
        ),
        (
            alignment >= coverage_threshold
        ).mean(axis=1),
        reviews.mean(axis=1),
        reviews.min(axis=1),
        reviews.max(axis=1),
        reviews.std(axis=1),
        sorted_reviews[
            :, -min(2, reviews.shape[1]):
        ].mean(axis=1),
        relative.mean(axis=1),
        relative.max(axis=1),
        (
            (relative >= 0)
            & (alignment > 0)
        ).mean(axis=1)
    ]).astype(np.float32)

def extract_one(
    candidate_ids,
    reviews
):

    phrases, owners = review_phrases(
        reviews
    )

    q = vectorizer.transform(
        phrases
    ).tocsr()

    valid = q.getnnz(axis=1) > 0

    if not valid.any():

        return np.zeros(
            (
                len(candidate_ids),
                len(feature_names)
            ),
            dtype=np.float32
        )

    q = q[valid]
    owners = owners[valid]

    active = np.unique(q.indices)

    segments = []
    offsets = []

    for pid in candidate_ids:

        offsets.append(len(segments))

        segments.extend(
            product_text_cache[int(pid)]
        )

    offsets = np.asarray(offsets)

    segment_matrix = (
        vectorizer.transform(segments)
        .tocsr()
    )

    segment_active = (
        segment_matrix[:, active]
    )

    query_active = q[:, active]

    global_similarity = (
        segment_active
        @ query_active.T
    ).toarray()

    global_alignment = np.maximum.reduceat(
        global_similarity,
        offsets,
        axis=0
    )

    candidate_matrix = (
        products[candidate_ids][:, active]
    )

    df = np.asarray(
        candidate_matrix.getnnz(axis=0)
    ).reshape(-1)

    local_idf = (
        np.log(
            (len(candidate_ids) + 1)
            / (df + 1)
        ) + 1.0
    )

    local_idf = np.clip(
        local_idf,
        1.0,
        4.0
    )

    local_idf[df == 0] = 0.0

    weighted_query = normalize(
        query_active.multiply(
            local_idf[None, :]
        ).tocsr(),
        norm="l2",
        axis=1
    )

    local_similarity = (
        segment_active
        @ weighted_query.T
    ).toarray()

    local_alignment = np.maximum.reduceat(
        local_similarity,
        offsets,
        axis=0
    )

    global_features = alignment_statistics(
        global_alignment,
        owners
    )

    local_features = alignment_statistics(
        local_alignment,
        owners
    )

    return np.concatenate([
        global_features,
        local_features
    ], axis=1)

def extract_dataset(name, d):

    path = OUT / f"{name}_features.npz"

    ids = d["ids"]
    groups = d["global_indices"]

    if path.exists():

        cache = load_npz(path)

        assert np.array_equal(
            ids, cache["ids"]
        )

        assert np.array_equal(
            groups,
            cache["global_indices"]
        )

        assert list(
            cache["feature_names"]
        ) == feature_names

        print("Loaded:", name)

        return cache["features"]

    x = np.zeros(
        (
            ids.shape[0],
            ids.shape[1],
            len(feature_names)
        ),
        dtype=np.float32
    )

    for i, g in enumerate(groups):

        x[i] = extract_one(
            ids[i],
            train[int(g)]["reviews"]
        )

        if (i + 1) % 100 == 0:

            print(
                name,
                i + 1,
                "/",
                len(groups)
            )

    np.savez_compressed(
        path,
        ids=ids,
        global_indices=groups,
        features=x,
        feature_names=np.asarray(
            feature_names
        )
    )

    return x

print("\n===== PHRASE FEATURE EXTRACTION =====")

tune_phrase = extract_dataset(
    "tune",
    tune
)

holdout_phrase = extract_dataset(
    "holdout",
    holdout
)

def zscore(x):

    return (
        x - x.mean(
            axis=1,
            keepdims=True
        )
    ) / (
        x.std(
            axis=1,
            keepdims=True
        ) + 1e-8
    )

def clean(x):

    return np.nan_to_num(
        x.astype(np.float32),
        nan=0,
        posinf=0,
        neginf=0
    )

tune_raw = clean(tune["features"])
holdout_raw = clean(holdout["features"])

tune_labels = (
    tune["ids"]
    == tune["gold"][:, None]
).astype(np.int32)

valid_train = tune_labels.any(
    axis=1
)

matrices = {
    "control": (
        tune_raw,
        holdout_raw
    ),
    "global_phrase": (
        np.concatenate([
            tune_raw,
            tune_phrase[:, :, :14]
        ], axis=2),
        np.concatenate([
            holdout_raw,
            holdout_phrase[:, :, :14]
        ], axis=2)
    ),
    "local_phrase": (
        np.concatenate([
            tune_raw,
            tune_phrase[:, :, 14:]
        ], axis=2),
        np.concatenate([
            holdout_raw,
            holdout_phrase[:, :, 14:]
        ], axis=2)
    ),
    "full_phrase": (
        np.concatenate([
            tune_raw,
            tune_phrase
        ], axis=2),
        np.concatenate([
            holdout_raw,
            holdout_phrase
        ], axis=2)
    )
}

ids = holdout["ids"]
gold = holdout["gold"]
groups = holdout["global_indices"]
base = holdout["combined_scores"]

n, k = ids.shape

def ranks_of(order):

    ranked = np.take_along_axis(
        ids,
        order,
        axis=1
    )

    hits = (
        ranked == gold[:, None]
    )

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

v143 = load_npz(
    O / "discriminative_prf_v143/results.npz"
)

assert np.array_equal(
    ids, v143["ids"]
)

assert np.array_equal(
    gold, v143["gold"]
)

assert np.array_equal(
    groups, v143["global_indices"]
)

v142_order = v143["base_order"]
reference = ranks_of(v142_order)

assert np.isclose(
    (reference <= 10).mean(),
    0.719
)

original_order = np.argsort(
    -base,
    axis=1,
    kind="stable"
)

def evaluate(ranks):

    gain = (
        (reference > 10)
        & (ranks <= 10)
    )

    loss = (
        (reference <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{j}": float(
                (ranks <= j).mean()
            )
            for j in [
                1, 5, 10, 20, 30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def protected_order(score):

    ranked_score = np.take_along_axis(
        score,
        original_order,
        axis=1
    )

    tail = np.argsort(
        -ranked_score[:, 5:],
        axis=1,
        kind="stable"
    ) + 5

    local = np.concatenate([
        np.broadcast_to(
            np.arange(5)[None, :],
            (n, 5)
        ),
        tail
    ], axis=1)

    return np.take_along_axis(
        original_order,
        local,
        axis=1
    )

print("\n===== SEPARATE TUNE TRAINING =====")

results = []
rank_bank = [
    reference,
    ranks_of(original_order)
]

predictions = {}
rank_orders = {}

for mode, (xt, xv) in matrices.items():

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=250,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.75,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        xt[valid_train].reshape(
            -1,
            xt.shape[2]
        ),
        tune_labels[
            valid_train
        ].reshape(-1),
        group=np.full(
            int(valid_train.sum()),
            xt.shape[1],
            dtype=np.int32
        )
    )

    pred = model.predict(
        xv.reshape(
            -1,
            xv.shape[2]
        )
    ).reshape(n, k)

    score = (
        0.25 * zscore(base)
        + 0.75 * zscore(pred)
    )

    order = protected_order(score)
    ranks = ranks_of(order)

    predictions[mode] = pred
    rank_orders[mode] = order
    rank_bank.append(ranks)

    result = {
        "mode": mode,
        "features": int(xv.shape[2]),
        **evaluate(ranks)
    }

    results.append(result)

    print(json.dumps(result))

    imp = model.booster_.feature_importance(
        importance_type="gain"
    )

    if mode != "control":

        share = (
            imp[holdout_raw.shape[2]:].sum()
            / max(imp.sum(), 1e-8)
        )

        print(
            "New feature importance:",
            round(float(share), 5)
        )

    model.booster_.save_model(
        str(OUT / f"{mode}.txt")
    )

print("\n===== V151 MATCHED ABLATION =====")

for result in results:

    print(json.dumps(result))

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V151 ORACLE =====")

print(json.dumps(
    evaluate(oracle),
    indent=2
))

previous = load_npz(
    O / "field_semantic_v150/results.npz"
)

assert np.array_equal(
    groups,
    previous["global_indices"]
)

assert np.array_equal(
    gold,
    previous["gold"]
)

old_oracle = previous["global_oracle"]

global_oracle = np.minimum(
    old_oracle,
    oracle
)

oracle_result = {
    "previous_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_R10": float(
        (global_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (oracle <= 10)
        ).sum()
    )
}

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_result,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    oracle_ranks=oracle,
    global_oracle=global_oracle,
    **{
        f"pred_{name}": pred
        for name, pred in predictions.items()
    },
    **{
        f"order_{name}": order
        for name, order in rank_orders.items()
    }
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(reference),
        "results": results,
        "oracle": evaluate(oracle),
        "global_oracle": oracle_result
    }, f, indent=2)

print("\nSaved:", OUT)
print("Separate tune training completed.")
print("Independent final evaluation required.")
