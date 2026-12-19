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
import html
import time
import numpy as np
import lightgbm as lgb
import joblib

from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "attribute_bm25_v164"
OUT.mkdir(parents=True, exist_ok=True)

TOP = 50
START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def text(x):
    if isinstance(x, list):
        return " ".join(map(text, x))

    return re.sub(
        r"\s+", " ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

def clean(x):
    return np.nan_to_num(
        x.astype(np.float32),
        nan=0,
        posinf=0,
        neginf=0
    )

def zscore(x):

    valid = np.isfinite(x)

    count = valid.sum(
        axis=1, keepdims=True
    ).clip(min=1)

    mean = np.where(
        valid, x, 0
    ).sum(
        axis=1, keepdims=True
    ) / count

    diff = np.where(
        valid, x - mean, 0
    )

    std = np.sqrt(
        (diff ** 2).sum(
            axis=1, keepdims=True
        ) / count
    )

    return np.where(
        valid,
        diff / (std + 1e-8),
        np.nan
    ).astype(np.float32)

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

train = read(ROOT / "data/train_gold.json")

pids = read(O / "product_ids.json")

catalog = {
    p["item_id"]: p
    for p in read(ROOT / "data/catalog.json")
}

assert len(pids) == len(catalog) == 50000

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

FIELDS = [
    "title",
    "features",
    "description",
    "full"
]

def normalize(value):

    value = text(value).lower()

    value = re.sub(
        r"(?<=\d)\s+(?=(?:gb|tb|mb|mm|cm|kg|mah|hz|watt|inch)\b)",
        "",
        value
    )

    return value

def product_fields(pid):

    row = catalog[pids[int(pid)]]

    title = normalize(row.get("title"))
    store = normalize(row.get("store"))
    features = normalize(row.get("features"))
    description = normalize(row.get("description"))

    return [
        title,
        features,
        description,
        " ".join([
            title,
            store,
            features,
            description
        ])
    ]

cache_path = OUT / "bm25_index.joblib"

if cache_path.exists():

    cache = joblib.load(cache_path)

    assert cache["product_ids"] == pids
    assert cache["fields"] == FIELDS

    vectorizer = cache["vectorizer"]
    matrices = cache["matrices"]
    lengths = cache["lengths"]
    averages = cache["averages"]
    idf = cache["idf"]

    print("Loaded BM25 index.")

else:

    print("===== BUILDING BM25 INDEX =====")

    documents = [
        product_fields(i)
        for i in range(len(pids))
    ]

    vectorizer = CountVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w[\w.-]*\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85,
        max_features=300000,
        dtype=np.float32
    )

    full = vectorizer.fit_transform([
        row[3] for row in documents
    ]).tocsr()

    df = np.asarray(
        (full > 0).sum(axis=0)
    ).reshape(-1)

    idf = np.log1p(
        (len(pids) - df + 0.5)
        / (df + 0.5)
    ).astype(np.float32)

    matrices = {}
    lengths = {}
    averages = {}

    for j, field in enumerate(FIELDS):

        if field == "full":
            matrix = full
        else:
            matrix = vectorizer.transform([
                row[j] for row in documents
            ]).tocsr()

        dl = np.asarray(
            matrix.sum(axis=1)
        ).reshape(-1).astype(np.float32)

        matrices[field] = matrix
        lengths[field] = dl
        averages[field] = max(
            float(dl.mean()), 1.0
        )

        print(
            field,
            matrix.shape,
            "nnz:",
            matrix.nnz
        )

    del documents

    joblib.dump({
        "product_ids": pids,
        "fields": FIELDS,
        "vectorizer": vectorizer,
        "matrices": matrices,
        "lengths": lengths,
        "averages": averages,
        "idf": idf
    }, cache_path, compress=1)

terms = vectorizer.get_feature_names_out()

numeric_term = np.asarray([
    bool(re.search(r"\d", t))
    and " " not in t
    for t in terms
])

model_term = np.asarray([
    bool(re.search(r"[a-z]", t))
    and bool(re.search(r"\d", t))
    and " " not in t
    for t in terms
])

rare_threshold = float(
    np.quantile(idf, 0.80)
)

def reviews(global_index):

    values = [
        normalize(r.get("text", ""))
        for r in train[int(global_index)]["reviews"]
        if isinstance(r, dict)
    ]

    return [
        v for v in values if v
    ][:5] or [""]

feature_names = []

for field in FIELDS:

    for stat in [
        "mean",
        "max",
        "top2",
        "min",
        "std"
    ]:

        feature_names.append(
            f"bm25_{field}_{stat}"
        )

feature_names.extend([
    "global_idf_coverage",
    "local_idf_coverage",
    "rare_coverage",
    "numeric_coverage",
    "model_coverage",
    "numeric_unmatched_fraction",
    "model_unmatched_fraction",
    "shared_review_term_coverage",
    "title_local_coverage",
    "feature_local_coverage",
    "description_local_coverage",
    "best_field_mean",
    "best_field_max",
    "best_field_min"
])

def weighted_coverage(present, weights):

    denominator = float(weights.sum())

    if denominator <= 1e-8:

        return np.zeros(
            len(present),
            dtype=np.float32
        )

    return (
        present @ weights
        / denominator
    ).astype(np.float32)

def bm25_scores(field, ids, qterms, qmatrix):

    tf = matrices[field][ids][:, qterms]
    tf = tf.toarray().astype(np.float32)

    dl = lengths[field][ids]

    k1 = 1.2
    b = 0.75

    norm = k1 * (
        1 - b
        + b * dl / averages[field]
    )

    weighted = (
        tf * (k1 + 1)
        / (
            tf + norm[:, None] + 1e-8
        )
    )

    weighted *= idf[qterms][None, :]

    query = (
        qmatrix[:, qterms]
        .toarray() > 0
    ).astype(np.float32)

    return weighted @ query.T

def build_features(data, split, base_key):

    path = OUT / f"{split}_features.npz"

    ids = data["ids"]
    gold = data["gold"].reshape(-1)
    groups = data["global_indices"].reshape(-1)

    assert data["mask"].all()

    for q, y in zip(groups, gold):

        assert train[int(q)]["item_id"] == pids[int(y)]

    scores = data[base_key]

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    top_idx = order[:, :TOP]

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    candidates = ranked[:, :TOP]

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["candidates"],
            candidates
        )

        assert np.array_equal(
            cache["global_indices"],
            groups
        )

        assert np.array_equal(
            cache["gold"],
            gold
        )

        assert np.array_equal(
            cache["feature_names"],
            np.asarray(feature_names)
        )

        lexical = cache["features"]

    else:

        lexical = np.zeros(
            (
                len(ids),
                TOP,
                len(feature_names)
            ),
            dtype=np.float32
        )

        for i, g in enumerate(groups):

            rr = reviews(g)

            qmatrix = vectorizer.transform(rr)

            qterms = np.unique(
                qmatrix.indices
            )

            if not len(qterms):
                continue

            candidate_ids = ranked[i]

            present = (
                matrices["full"][candidate_ids][:, qterms]
                .toarray() > 0
            ).astype(np.float32)

            local_df = present.sum(axis=0)

            local_idf = np.log1p(
                (
                    len(candidate_ids)
                    - local_df + 0.5
                )
                / (local_df + 0.5)
            ).astype(np.float32)

            global_weights = idf[qterms]

            review_presence = (
                qmatrix[:, qterms]
                .toarray() > 0
            )

            review_counts = (
                review_presence
                .sum(axis=0)
            )

            rare = (
                global_weights
                >= rare_threshold
            )

            numeric = numeric_term[qterms]
            models = model_term[qterms]

            columns = []
            bm25_bank = []

            for field in FIELDS:

                s = bm25_scores(
                    field,
                    candidate_ids,
                    qterms,
                    qmatrix
                )

                bm25_bank.append(s)

                top2 = np.sort(
                    s,
                    axis=1
                )[:, -min(2, len(rr)):].mean(axis=1)

                columns.extend([
                    s.mean(axis=1),
                    s.max(axis=1),
                    top2,
                    s.min(axis=1),
                    s.std(axis=1)
                ])

            global_cov = weighted_coverage(
                present,
                global_weights
            )

            local_cov = weighted_coverage(
                present,
                local_idf
            )

            rare_cov = weighted_coverage(
                present,
                global_weights * rare
            )

            numeric_cov = weighted_coverage(
                present,
                global_weights * numeric
            )

            model_cov = weighted_coverage(
                present,
                global_weights * models
            )

            numeric_missing = (
                1.0 - numeric_cov
                if numeric.any()
                else np.zeros(len(present))
            )

            model_missing = (
                1.0 - model_cov
                if models.any()
                else np.zeros(len(present))
            )

            shared = weighted_coverage(
                present,
                global_weights
                * (review_counts >= 2)
                * review_counts
            )

            columns.extend([
                global_cov,
                local_cov,
                rare_cov,
                numeric_cov,
                model_cov,
                numeric_missing,
                model_missing,
                shared
            ])

            for field in [
                "title",
                "features",
                "description"
            ]:

                field_present = (
                    matrices[field][candidate_ids][:, qterms]
                    .toarray() > 0
                ).astype(np.float32)

                columns.append(
                    weighted_coverage(
                        field_present,
                        local_idf
                    )
                )

            normalized_fields = []

            for s in bm25_bank[:3]:

                mean = s.mean(
                    axis=0, keepdims=True
                )

                std = s.std(
                    axis=0, keepdims=True
                )

                normalized_fields.append(
                    (s - mean)
                    / (std + 1e-8)
                )

            best_field = np.max(
                np.stack(
                    normalized_fields,
                    axis=2
                ),
                axis=2
            )

            columns.extend([
                best_field.mean(axis=1),
                best_field.max(axis=1),
                best_field.min(axis=1)
            ])

            lexical[i] = np.column_stack(
                columns
            )[:TOP]

            if (i + 1) % 200 == 0:

                print(
                    split,
                    "completed:",
                    i + 1,
                    "/",
                    len(ids),
                    flush=True
                )

        assert np.isfinite(lexical).all()

        np.savez_compressed(
            path,
            candidates=candidates,
            gold=gold,
            global_indices=groups,
            features=lexical,
            feature_names=np.asarray(
                feature_names
            )
        )

    raw = np.take_along_axis(
        clean(data["features"]),
        top_idx[:, :, None],
        axis=1
    )

    semantic = load(
        O / "bidirectional_alignment_v153"
        / f"{split}_features.npz"
    )

    assert np.array_equal(
        semantic["ids"], ids
    )

    assert np.array_equal(
        semantic["global_indices"],
        groups
    )

    sem = np.take_along_axis(
        clean(semantic["features"]),
        top_idx[:, :, None],
        axis=1
    )

    dense = load(
        O / "multiview_dense_v163"
        / f"{split}_features.npz"
    )

    assert np.array_equal(
        dense["candidates"],
        candidates
    )

    assert np.array_equal(
        dense["groups"],
        groups
    )

    assert np.array_equal(
        dense["gold"],
        gold
    )

    dense_features = dense["features"]

    sem_features = np.concatenate([
        sem,
        zscore(sem)
    ], axis=2)

    dense_features = np.concatenate([
        dense_features,
        zscore(dense_features)
    ], axis=2)

    lexical_features = np.concatenate([
        lexical,
        zscore(lexical)
    ], axis=2)

    combined = np.concatenate([
        raw,
        sem_features,
        dense_features
    ], axis=2)

    matrices_out = {
        "control": raw,

        "lexical": np.concatenate([
            raw,
            lexical_features
        ], axis=2),

        "semantic_dense": combined,

        "semantic_dense_lexical": np.concatenate([
            combined,
            lexical_features
        ], axis=2)
    }

    return {
        "candidates": candidates,
        "ranked": ranked,
        "gold": gold,
        "groups": groups,
        "base_scores": np.take_along_axis(
            scores,
            top_idx,
            axis=1
        ),
        "matrices": matrices_out
    }

tr = build_features(
    tune, "tune", "combined_oof"
)

va = build_features(
    hold, "holdout", "combined_scores"
)

def ranks_of(ranked, gold):

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

baseline = ranks_of(
    va["ranked"],
    va["gold"]
)

def metrics(ranks):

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
                1, 5, 10, 20, 30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def rank_scores(scores, protect=0):

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (len(scores), protect)
    )

    tail = np.argsort(
        -scores[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    order = np.concatenate([
        prefix,
        tail
    ], axis=1)

    ranked = np.concatenate([
        np.take_along_axis(
            va["candidates"],
            order,
            axis=1
        ),
        va["ranked"][:, TOP:]
    ], axis=1)

    return ranks_of(
        ranked,
        va["gold"]
    ), ranked

print("\n===== V164 BASELINE =====")

print(json.dumps(
    metrics(baseline),
    indent=2
))

labels = (
    tr["candidates"]
    == tr["gold"][:, None]
).astype(np.int32)

valid = np.flatnonzero(
    labels.any(axis=1)
)

results = []
saved = {}
rank_bank = [baseline]

for mode in tr["matrices"]:

    x = tr["matrices"][mode]
    v = va["matrices"][mode]

    dim = x.shape[2]

    print("\n===== TRAINING:", mode, "=====")

    print("Features:", dim)
    print("Training groups:", len(valid))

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
        colsample_bytree=0.75,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        x[valid].reshape(-1, dim),
        labels[valid].reshape(-1),
        group=np.full(
            len(valid),
            TOP,
            dtype=np.int32
        )
    )

    pred = model.predict(
        v.reshape(-1, dim)
    ).reshape(
        len(v),
        TOP
    )

    direct, _ = rank_scores(pred)

    fused_score = (
        0.25 * zscore(va["base_scores"])
        + 0.75 * zscore(pred)
    )

    fused, ranked = rank_scores(
        fused_score,
        protect=5
    )

    result = {
        "mode": mode,
        "features": dim,
        "direct": metrics(direct),
        "fused": metrics(fused)
    }

    results.append(result)

    rank_bank.extend([
        direct,
        fused
    ])

    saved[f"{mode}_scores"] = pred
    saved[f"{mode}_ranked"] = ranked
    saved[f"{mode}_direct_ranks"] = direct
    saved[f"{mode}_fused_ranks"] = fused

    model.booster_.save_model(
        str(OUT / f"{mode}.txt")
    )

    print(json.dumps(
        result,
        indent=2
    ))

print("\n===== V164 MATCHED ABLATION =====")

for row in results:
    print(json.dumps(row))

previous = load(
    O / "multiview_dense_v163/results.npz"
)

assert np.array_equal(
    previous["ids"],
    hold["ids"]
)

assert np.array_equal(
    previous["gold"],
    hold["gold"]
)

assert np.array_equal(
    previous["global_indices"],
    hold["global_indices"]
)

old_oracle = previous["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

new_oracle = np.minimum(
    oracle,
    old_oracle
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

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold["gold"],
    global_indices=hold["global_indices"],
    candidates=va["candidates"],
    baseline_ranks=baseline,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": metrics(baseline),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Development evaluation only.")
