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
import re
import html

import numpy as np
import joblib
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "sparse_retrieval_v188_v189"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
TOP = 500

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

def normalize(x):
    return re.sub(
        r"(?<=\d)\s+(?=(?:gb|tb|mb|mm|cm|kg|mah|hz|watt|inch)\b)",
        "",
        text(x).lower()
    )

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v175 = load(
    O / "full_corpus_dense_v175/results.npz"
)

train = read(ROOT / "data/train_gold.json")

pids = read(O / "product_ids.json")

index = joblib.load(
    O / "attribute_bm25_v164/bm25_index.joblib"
)

assert list(index["product_ids"]) == pids

assert len(pids) == 50000

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

for d in [v171, v175]:
    assert np.array_equal(
        d["ids"], hold["ids"]
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        hold["global_indices"].reshape(-1)
    )

    assert np.array_equal(
        d["gold"].reshape(-1),
        hold["gold"].reshape(-1)
    )

for d in [tune, hold]:
    for g, y in zip(
        d["global_indices"],
        d["gold"]
    ):
        assert (
            str(train[int(g)]["item_id"])
            == str(pids[int(y)])
        )

vectorizer = index["vectorizer"]

idf = np.asarray(
    index["idf"],
    dtype=np.float32
)

fields = [
    "title",
    "features",
    "description",
    "full"
]

terms = vectorizer.get_feature_names_out()

numeric = np.asarray([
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

phrase = np.asarray([
    " " in t for t in terms
])

N_PRODUCTS = len(pids)

print("===== V188 V189 DATA STATUS =====")

print(json.dumps({
    "products": N_PRODUCTS,
    "vocabulary": len(terms),
    "tune_queries": len(tune["ids"]),
    "holdout_queries": len(hold["ids"]),
    "fields": fields,
    "gpu_used": False
}, indent=2))

print("\n===== BUILDING SPARSE SEARCH MATRICES =====")

tfidf_index = {}
bm25f_index = {}

tfidf_idf = (
    np.log(
        (N_PRODUCTS + 1.0)
        / (
            np.asarray(
                index["matrices"]["full"]
                .getnnz(axis=0)
            ) + 1.0
        )
    ) + 1.0
).astype(np.float32)

for field in fields:

    matrix = index["matrices"][field].tocsr()

    matrix = matrix.astype(
        np.float32,
        copy=False
    )

    tfidf = matrix.copy()

    tfidf.data = (
        1.0 + np.log(tfidf.data)
    )

    tfidf.data *= tfidf_idf[
        tfidf.indices
    ]

    norms = np.sqrt(
        np.asarray(
            tfidf.multiply(tfidf)
            .sum(axis=1)
        ).reshape(-1)
    )

    inverse = (
        1.0 / np.maximum(norms, 1e-8)
    ).astype(np.float32)

    tfidf = tfidf.multiply(
        inverse[:, None]
    ).tocsc()

    tfidf_index[field] = tfidf

    dl = np.asarray(
        index["lengths"][field],
        dtype=np.float32
    )

    avg = max(
        float(index["averages"][field]),
        1.0
    )

    b = {
        "title": 0.30,
        "features": 0.60,
        "description": 0.75,
        "full": 0.75
    }[field]

    norm = (
        1.0 - b
        + b * dl / avg
    )

    normalized_tf = matrix.multiply(
        (1.0 / norm)[:, None]
    ).tocsc()

    bm25f_index[field] = normalized_tf

    print(json.dumps({
        "field": field,
        "shape": list(matrix.shape),
        "nonzero": int(matrix.nnz),
        "elapsed_seconds": round(
            time.perf_counter() - START, 2
        )
    }), flush=True)

def review_texts(g):

    values = [
        normalize(r.get("text", ""))
        for r in train[int(g)]["reviews"]
        if isinstance(r, dict)
    ]

    return [
        r for r in values if r
    ][:5] or [""]

def normalize_vector(x):

    return (
        x / max(
            float(np.linalg.norm(x)),
            1e-8
        )
    ).astype(np.float32)

def query_representation(g):

    rr = review_texts(g)

    qmatrix = vectorizer.transform(rr)

    counts = np.asarray(
        qmatrix.sum(axis=0)
    ).reshape(-1)

    support = np.asarray(
        (qmatrix > 0).sum(axis=0)
    ).reshape(-1)

    qterms = np.flatnonzero(
        counts > 0
    )

    if not len(qterms):
        return None

    freq = counts[qterms].astype(
        np.float32
    )

    repeat = support[qterms].astype(
        np.float32
    )

    tf_weight = (
        1.0 + np.log(freq)
    )

    standard_tfidf = normalize_vector(
        tf_weight * tfidf_idf[qterms]
    )

    evidence = (
        1.0
        + 0.25 * np.log1p(
            np.maximum(repeat - 1.0, 0)
        )
        + 0.20 * numeric[qterms]
        + 0.20 * model_term[qterms]
        + 0.10 * phrase[qterms]
    ).astype(np.float32)

    evidence_tfidf = normalize_vector(
        tf_weight
        * tfidf_idf[qterms]
        * evidence
    )

    return {
        "terms": qterms,
        "tfidf": standard_tfidf,
        "evidence_tfidf": evidence_tfidf,
        "bm25": idf[qterms],
        "evidence_bm25": (
            idf[qterms] * evidence
        )
    }

def tfidf_scores(query, weights, evidence):

    qterms = query["terms"]

    q = query[
        "evidence_tfidf"
        if evidence
        else "tfidf"
    ]

    scores = np.zeros(
        N_PRODUCTS,
        dtype=np.float32
    )

    for field, weight in weights.items():

        if weight == 0:
            continue

        values = (
            tfidf_index[field][:, qterms]
            @ q
        )

        scores += (
            float(weight)
            * np.asarray(values).reshape(-1)
        )

    return scores

def bm25f_scores(
    query,
    weights,
    evidence,
    k1=1.2
):

    qterms = query["terms"]

    combined = None

    for field, weight in weights.items():

        if weight == 0:
            continue

        current = (
            bm25f_index[field][:, qterms]
            * float(weight)
        )

        combined = (
            current
            if combined is None
            else combined + current
        )

    combined = combined.tocsc()

    combined.data = (
        (k1 + 1.0) * combined.data
        / (k1 + combined.data)
    )

    q = query[
        "evidence_bm25"
        if evidence
        else "bm25"
    ]

    return np.asarray(
        combined @ q
    ).reshape(-1).astype(np.float32)

CONFIGS = {
    "tfidf_control": {
        "type": "tfidf",
        "weights": {
            "full": 1.0
        },
        "evidence": False
    },
    "tfidf_field_balanced": {
        "type": "tfidf",
        "weights": {
            "title": 0.40,
            "features": 0.40,
            "description": 0.20
        },
        "evidence": False
    },
    "tfidf_field_title": {
        "type": "tfidf",
        "weights": {
            "title": 0.60,
            "features": 0.30,
            "description": 0.10
        },
        "evidence": False
    },
    "tfidf_evidence": {
        "type": "tfidf",
        "weights": {
            "title": 0.40,
            "features": 0.40,
            "description": 0.20
        },
        "evidence": True
    },
    "bm25_control": {
        "type": "bm25",
        "weights": {
            "full": 1.0
        },
        "evidence": False
    },
    "bm25f_balanced": {
        "type": "bm25",
        "weights": {
            "title": 2.0,
            "features": 1.5,
            "description": 0.75
        },
        "evidence": False
    },
    "bm25f_title": {
        "type": "bm25",
        "weights": {
            "title": 3.0,
            "features": 1.5,
            "description": 0.50
        },
        "evidence": False
    },
    "bm25f_evidence": {
        "type": "bm25",
        "weights": {
            "title": 2.0,
            "features": 1.5,
            "description": 0.75
        },
        "evidence": True
    }
}

def topk(scores):

    assert scores.shape == (N_PRODUCTS,)
    assert np.isfinite(scores).all()

    ranked = np.argsort(
        -scores,
        kind="stable"
    )[:TOP]

    return (
        ranked.astype(np.int32),
        scores[ranked].astype(np.float32)
    )

def search(query, config):

    if query is None:

        return (
            np.arange(
                TOP,
                dtype=np.int32
            ),
            np.zeros(
                TOP,
                dtype=np.float32
            )
        )

    if config["type"] == "tfidf":

        scores = tfidf_scores(
            query,
            config["weights"],
            config["evidence"]
        )

    else:

        scores = bm25f_scores(
            query,
            config["weights"],
            config["evidence"]
        )

    return topk(scores)

def evaluate_split(data, split):

    groups = data[
        "global_indices"
    ].reshape(-1)

    gold = data[
        "gold"
    ].reshape(-1)

    path = OUT / f"{split}_retrieval.npz"

    config_json = json.dumps(
        CONFIGS,
        sort_keys=True
    )

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["global_indices"],
            groups
        )

        assert np.array_equal(
            cache["gold"], gold
        )

        assert (
            cache["configs_json"].item()
            == config_json
        )

        print("Loaded:", split)

        return cache

    ranked = {
        name: np.empty(
            (len(groups), TOP),
            dtype=np.int32
        )
        for name in CONFIGS
    }

    scores = {
        name: np.empty(
            (len(groups), TOP),
            dtype=np.float32
        )
        for name in CONFIGS
    }

    for i, g in enumerate(groups):

        query = query_representation(g)

        for name, config in CONFIGS.items():

            rr, ss = search(
                query,
                config
            )

            ranked[name][i] = rr

            scores[name][i] = ss

        if (
            (i + 1) % 100 == 0
            or i + 1 == len(groups)
        ):

            print(json.dumps({
                "stage": split,
                "completed": i + 1,
                "total": len(groups),
                "models": len(CONFIGS),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

    payload = {
        "global_indices": groups,
        "gold": gold,
        "configs_json": np.asarray(
            config_json
        )
    }

    for name in CONFIGS:

        payload[f"{name}_ranked"] = (
            ranked[name]
        )

        payload[f"{name}_scores"] = (
            scores[name]
        )

    np.savez_compressed(
        path,
        **payload
    )

    return payload

def ranks_of(ranked, gold):

    hits = (
        ranked == gold[:, None]
    )

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

def metrics(ranks):

    return {
        f"R@{k}": float(
            (ranks <= k).mean()
        )
        for k in [
            1, 5, 10, 20,
            50, 100, 300, 500
        ]
    }

print("\n===== TUNE FULL CORPUS RETRIEVAL =====")

tune_result = evaluate_split(
    tune, "tune"
)

tune_gold = tune[
    "gold"
].reshape(-1)

tune_reports = {}

for name in CONFIGS:

    ranks = ranks_of(
        tune_result[f"{name}_ranked"],
        tune_gold
    )

    tune_reports[name] = metrics(
        ranks
    )

    print(json.dumps({
        "split": "tune",
        "model": name,
        **tune_reports[name]
    }), flush=True)

def choose(family):

    names = [
        name for name in CONFIGS
        if CONFIGS[name]["type"] == family
    ]

    return max(
        names,
        key=lambda name: (
            tune_reports[name]["R@100"],
            tune_reports[name]["R@10"],
            tune_reports[name]["R@300"]
        )
    )

best_tfidf = choose("tfidf")

best_bm25 = choose("bm25")

selected_names = [
    best_tfidf,
    best_bm25
]

print("\n===== TUNE SELECTED MODELS =====")

print(json.dumps({
    "tfidf": best_tfidf,
    "bm25": best_bm25
}, indent=2))

print("\n===== HOLDOUT FULL CORPUS RETRIEVAL =====")

hold_result = evaluate_split(
    hold, "holdout"
)

gold = hold[
    "gold"
].reshape(-1)

reference = v171[
    "best_ranked"
]

base_ranks = ranks_of(
    reference, gold
)

assert np.isclose(
    (base_ranks <= 10).mean(),
    0.740
)

hold_reports = {}

rank_bank = []

for name in CONFIGS:

    ranks = ranks_of(
        hold_result[f"{name}_ranked"],
        gold
    )

    rank_bank.append(ranks)

    report = {
        **metrics(ranks),
        "unique_hits_vs_v171_R10": int(
            (
                (base_ranks > 10)
                & (ranks <= 10)
            ).sum()
        ),
        "recovered_v171_missing": int(
            (
                (base_ranks > 500)
                & (ranks <= 500)
            ).sum()
        )
    }

    hold_reports[name] = report

    print(json.dumps({
        "split": "holdout",
        "model": name,
        **report
    }), flush=True)

print("\n===== SPARSE DENSE COMPLEMENTARITY =====")

selected_sparse = [
    hold_result[f"{name}_ranked"]
    for name in selected_names
]

sparse_oracle = np.minimum(
    ranks_of(selected_sparse[0], gold),
    ranks_of(selected_sparse[1], gold)
)

old_pool = v175[
    "full_union"
]

assert old_pool.ndim == 2

old_pool_hits = (
    old_pool == gold[:, None]
).any(axis=1)

union_reports = []

for k in [100, 300, 500]:

    union_hits = old_pool_hits.copy()

    for ranked in selected_sparse:

        union_hits |= (
            ranked[:, :k]
            == gold[:, None]
        ).any(axis=1)

    report = {
        "sparse_top_k": k,
        "previous_pool_recall": float(
            old_pool_hits.mean()
        ),
        "expanded_pool_recall": float(
            union_hits.mean()
        ),
        "new_gold_recovered": int(
            (
                ~old_pool_hits
                & union_hits
            ).sum()
        )
    }

    union_reports.append(report)

    print(json.dumps(report))

print("\n===== HARD NEGATIVE POTENTIAL =====")

for name in selected_names:

    ranked = hold_result[
        f"{name}_ranked"
    ]

    ranks = ranks_of(
        ranked, gold
    )

    overlap = np.asarray([
        len(
            set(ranked[i, :100])
            & set(reference[i, :100])
        )
        for i in range(len(gold))
    ])

    print(json.dumps({
        "model": name,
        "mean_overlap_with_v171_top100":
            float(overlap.mean()),
        "mean_new_candidates":
            float((100 - overlap).mean()),
        "v171_failures_retrieved_top10": int(
            (
                (base_ranks > 10)
                & (ranks <= 10)
            ).sum()
        )
    }))

old_oracle = load(
    O / "large_scale_boundary_v184/results.npz"
)["global_oracle"]

all_sparse_oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

updated_oracle = np.minimum(
    old_oracle,
    all_sparse_oracle
)

oracle_report = {
    "selected_sparse_oracle_R10": float(
        (sparse_oracle <= 10).mean()
    ),
    "previous_global_oracle_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_global_oracle_R10": float(
        (updated_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (all_sparse_oracle <= 10)
        ).sum()
    )
}

summary = {
    "selected_models": selected_names,
    "tune_results": tune_reports,
    "holdout_results": hold_reports,
    "pool_expansion": union_reports,
    "oracle": oracle_report,
    "gpu_used": False,
    "new_training": False,
    "elapsed_seconds": round(
        time.perf_counter() - START,
        2
    )
}

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=gold,
    global_indices=hold["global_indices"],
    baseline_ranks=base_ranks,
    sparse_oracle=sparse_oracle,
    global_oracle=updated_oracle,
    selected_models=np.asarray(
        selected_names
    ),
    **{
        f"{name}_ranked":
            hold_result[f"{name}_ranked"]
        for name in CONFIGS
    },
    **{
        f"{name}_scores":
            hold_result[f"{name}_scores"]
        for name in CONFIGS
    }
)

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

print("\n===== V188 V189 FINAL STATUS =====")

print(json.dumps(
    summary,
    indent=2
))

print("\nSaved:", OUT)
print("GPU used: No")
print("No new BERT inference.")
print("No model training.")
print("No Kaggle submission.")
