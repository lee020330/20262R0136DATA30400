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
import lightgbm as lgb

from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "discriminative_attributes_v180"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
SEED = 42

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

v176 = load(
    O / "supervised_stacking_v176/results.npz"
)

train = read(ROOT / "data/train_gold.json")
pids = read(O / "product_ids.json")

index = joblib.load(
    O / "attribute_bm25_v164/bm25_index.joblib"
)

assert list(index["product_ids"]) == pids

vectorizer = index["vectorizer"]
matrices = index["matrices"]
idf = np.asarray(index["idf"])

terms = vectorizer.get_feature_names_out()

numeric = np.asarray([
    bool(re.search(r"\d", t))
    and " " not in t
    for t in terms
])

model_term = np.asarray([
    bool(re.search(r"\d", t))
    and bool(re.search(r"[a-z]", t))
    and " " not in t
    for t in terms
])

bigram = np.asarray([
    " " in t for t in terms
])

rare = idf >= np.quantile(idf, 0.80)

ids = hold["ids"]
gold = hold["gold"].reshape(-1)
groups = hold["global_indices"].reshape(-1)

for d in [v171, v176]:

    assert np.array_equal(d["ids"], ids)

    assert np.array_equal(
        d["gold"].reshape(-1), gold
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        groups
    )

assert not np.intersect1d(
    tune["global_indices"], groups
).size

assert not np.intersect1d(
    tune["gold"], gold
).size

for d in [tune, hold]:

    assert d["mask"].all()

    for g, y in zip(
        d["global_indices"],
        d["gold"]
    ):
        assert (
            train[int(g)]["item_id"]
            == pids[int(y)]
        )

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

def zscore(x):
    x = x.astype(np.float32)

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True) + 1e-8
    )

def weighted_mean(present, weight):

    total = weight.sum()

    if total <= 1e-8:
        return np.zeros(
            len(present),
            dtype=np.float32
        )

    return (
        present @ weight / total
    ).astype(np.float32)

def review_texts(g):

    values = [
        normalize(r.get("text", ""))
        for r in train[int(g)]["reviews"]
        if isinstance(r, dict)
    ]

    return [
        v for v in values if v
    ][:5] or [""]

FIELDS = [
    "title",
    "features",
    "description",
    "full"
]

feature_names = []

for field in FIELDS:

    feature_names.extend([
        f"{field}_competitive_coverage",
        f"{field}_competitive_shared",
        f"{field}_exclusive_coverage",
        f"{field}_rival_advantage",
        f"{field}_rival_missing",
        f"{field}_review_advantage_mean",
        f"{field}_review_advantage_min"
    ])

feature_names.extend([
    "numeric_competitive_coverage",
    "model_competitive_coverage",
    "bigram_competitive_coverage",
    "rare_competitive_coverage",
    "numeric_exclusive_coverage",
    "model_exclusive_coverage",
    "bigram_exclusive_coverage",
    "rare_exclusive_coverage",
    "rival_top5_advantage",
    "rival_top10_advantage",
    "rival_top20_advantage",
    "review_positive_advantage_fraction"
])

D = len(feature_names)

assert D == 40

def extract_query(
    global_index,
    candidate_ids,
    base_scores
):

    rr = review_texts(global_index)

    qmatrix = vectorizer.transform(rr)

    qterms = np.unique(
        qmatrix.indices
    )

    K = len(candidate_ids)

    if not len(qterms):

        return np.zeros(
            (K, D),
            dtype=np.float32
        )

    review_present = (
        qmatrix[:, qterms]
        .toarray() > 0
    ).astype(np.float32)

    review_counts = review_present.sum(
        axis=0
    )

    global_weight = idf[
        qterms
    ].astype(np.float32)

    order = np.argsort(
        -base_scores,
        kind="stable"
    )

    def rival_presence(present, k):

        selected = order[:k]

        rivals = present[selected]

        total = rivals.sum(axis=0)

        membership = np.zeros(
            len(present),
            dtype=np.float32
        )

        membership[selected] = 1.0

        count = (
            total[None, :]
            - membership[:, None] * present
        )

        denominator = (
            len(selected) - membership
        ).clip(min=1)

        return (
            count / denominator[:, None]
        )

    columns = []

    full_present = None
    full_weight = None
    full_exclusive = None
    full_advantage = None

    for field in FIELDS:

        present = (
            matrices[field][candidate_ids][:, qterms]
            .toarray() > 0
        ).astype(np.float32)

        local_df = present.sum(
            axis=0
        )

        local_idf = np.log1p(
            (
                K - local_df + 0.5
            ) / (
                local_df + 0.5
            )
        ).astype(np.float32)

        weight = global_weight * local_idf

        rival = rival_presence(
            present, 10
        )

        exclusive = (
            present
            * (rival == 0)
        )

        advantage = present - rival

        coverage = weighted_mean(
            present,
            weight
        )

        shared = weighted_mean(
            present,
            weight * (review_counts >= 2)
        )

        exclusive_coverage = weighted_mean(
            exclusive,
            weight
        )

        rival_advantage = weighted_mean(
            advantage,
            weight
        )

        rival_missing = weighted_mean(
            (1 - present) * rival,
            weight
        )

        review_weight = (
            review_present
            * weight[None, :]
        )

        review_denominator = (
            review_weight.sum(axis=1)
            .clip(min=1e-8)
        )

        review_advantage = (
            advantage @ review_weight.T
        ) / review_denominator[None, :]

        columns.extend([
            coverage,
            shared,
            exclusive_coverage,
            rival_advantage,
            rival_missing,
            review_advantage.mean(axis=1),
            review_advantage.min(axis=1)
        ])

        if field == "full":

            full_present = present
            full_weight = weight
            full_exclusive = exclusive
            full_advantage = review_advantage

    attribute_masks = [
        numeric[qterms],
        model_term[qterms],
        bigram[qterms],
        rare[qterms]
    ]

    for attribute_mask in attribute_masks:

        columns.append(
            weighted_mean(
                full_present,
                full_weight * attribute_mask
            )
        )

    for attribute_mask in attribute_masks:

        columns.append(
            weighted_mean(
                full_exclusive,
                full_weight * attribute_mask
            )
        )

    for k in [5, 10, 20]:

        rival = rival_presence(
            full_present, k
        )

        columns.append(
            weighted_mean(
                full_present - rival,
                full_weight
            )
        )

    columns.append(
        (full_advantage > 0)
        .mean(axis=1)
    )

    result = np.column_stack(
        columns
    ).astype(np.float32)

    assert result.shape == (K, D)
    assert np.isfinite(result).all()

    return result

def build_features(
    data,
    split,
    base_key
):

    path = OUT / f"{split}_features.npz"

    candidate_ids = data["ids"]
    query_groups = data[
        "global_indices"
    ].reshape(-1)

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["ids"], candidate_ids
        )

        assert np.array_equal(
            cache["global_indices"],
            query_groups
        )

        assert (
            cache["feature_names"].tolist()
            == feature_names
        )

        assert np.array_equal(
            cache["base_scores"],
            data[base_key]
        )

        assert cache["features"].shape == (
            len(candidate_ids),
            candidate_ids.shape[1],
            D
        )

        assert np.isfinite(
            cache["features"]
        ).all()

        print("Loaded:", split)

        return cache["features"]

    result = np.zeros(
        (
            len(candidate_ids),
            candidate_ids.shape[1],
            D
        ),
        dtype=np.float32
    )

    for i, g in enumerate(query_groups):

        result[i] = extract_query(
            int(g),
            candidate_ids[i],
            data[base_key][i]
        )

        if (
            (i + 1) % 200 == 0
            or i + 1 == len(result)
        ):

            print(json.dumps({
                "stage": split,
                "completed": i + 1,
                "total": len(result),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

    assert np.isfinite(result).all()

    np.savez_compressed(
        path,
        ids=candidate_ids,
        gold=data["gold"],
        global_indices=query_groups,
        base_scores=data[base_key],
        features=result,
        feature_names=np.asarray(feature_names)
    )

    return result

print("===== V180 FEATURE EXTRACTION =====")

Ft = build_features(
    tune,
    "tune",
    "combined_oof"
)

Fh = build_features(
    hold,
    "holdout",
    "combined_scores"
)

print("\n===== V180 DATA STATUS =====")

print(json.dumps({
    "tune_shape": list(Ft.shape),
    "holdout_shape": list(Fh.shape),
    "new_features": D,
    "gpu_used": False
}, indent=2))

def ordered_ids(data, key):

    return np.take_along_axis(
        data["ids"],
        np.argsort(
            -data[key],
            axis=1,
            kind="stable"
        ),
        axis=1
    )

tune_gold = tune["gold"].reshape(-1)

tune_reference = ordered_ids(
    tune,
    "combined_oof"
)

hold_reference = v171["best_ranked"]

def ranks_of(ranked, labels):

    hit = ranked == labels[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

tune_base = ranks_of(
    tune_reference,
    tune_gold
)

hold_base = ranks_of(
    hold_reference,
    gold
)

assert np.isclose(
    (hold_base <= 10).mean(),
    0.740
)

def metrics(ranks, baseline):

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
                30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def rank_scores(candidate_ids, scores):

    return np.take_along_axis(
        candidate_ids,
        np.argsort(
            -scores,
            axis=1,
            kind="stable"
        ),
        axis=1
    )

def fuse(
    candidate_ids,
    scores,
    reference,
    alpha
):

    if alpha == 0:
        return reference.copy()

    result = reference.copy()

    for i in range(len(reference)):

        lookup = {
            int(pid): j
            for j, pid in enumerate(
                candidate_ids[i]
            )
        }

        positions = np.asarray([
            j
            for j, pid in enumerate(
                reference[i]
            )
            if int(pid) in lookup
        ], dtype=np.int32)

        products = reference[
            i, positions
        ]

        cols = np.asarray([
            lookup[int(p)]
            for p in products
        ])

        base_signal = zscore(
            -np.log(
                positions[None, :] + 1
            )
        )[0]

        model_signal = zscore(
            scores[i, cols][None, :]
        )[0]

        signal = (
            (1 - alpha) * base_signal
            + alpha * model_signal
        )

        mutable = np.flatnonzero(
            positions >= 5
        )

        order = mutable[
            np.argsort(
                -signal[mutable],
                kind="stable"
            )
        ]

        result[
            i, positions[mutable]
        ] = products[order]

    return result

raw_t = tune["features"].astype(
    np.float32
)

raw_h = hold["features"].astype(
    np.float32
)

new_t = np.concatenate([
    Ft, zscore(Ft)
], axis=2)

new_h = np.concatenate([
    Fh, zscore(Fh)
], axis=2)

arms = {
    "control": (
        raw_t, raw_h
    ),
    "discriminative_only": (
        new_t, new_h
    ),
    "combined": (
        np.concatenate([
            raw_t, new_t
        ], axis=2),
        np.concatenate([
            raw_h, new_h
        ], axis=2)
    )
}

labels = (
    tune["ids"] == tune_gold[:, None]
).astype(np.int32)

def fit_ranker(X, rows):

    rows = rows[
        labels[rows].any(axis=1)
    ]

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
        random_state=SEED,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        X[rows].reshape(
            -1, X.shape[-1]
        ),
        labels[rows].reshape(-1),
        group=[X.shape[1]] * len(rows)
    )

    return model

def predict(model, X):

    return model.predict(
        X.reshape(-1, X.shape[-1])
    ).reshape(X.shape[:2]).astype(
        np.float32
    )

ALPHAS = [
    0.0, 0.05, 0.1,
    0.2, 0.35, 0.5
]

splitter = GroupKFold(
    n_splits=5
)

saved = {}
reports = []
rank_bank = [hold_base]

for name, (Xt, Xh) in arms.items():

    print(
        "\n===== V180 TRAINING:",
        name, "====="
    )

    oof = np.full(
        tune["ids"].shape,
        np.nan,
        dtype=np.float32
    )

    for fold, (tr, va) in enumerate(
        splitter.split(
            Xt,
            groups=tune_gold
        ),
        1
    ):

        model = fit_ranker(
            Xt, tr
        )

        oof[va] = predict(
            model, Xt[va]
        )

        print(json.dumps({
            "model": name,
            "fold": fold,
            "features": Xt.shape[-1],
            "training_queries": len(tr)
        }), flush=True)

    assert np.isfinite(oof).all()

    records = []

    for alpha in ALPHAS:

        ranked = fuse(
            tune["ids"],
            oof,
            tune_reference,
            alpha
        )

        ranks = ranks_of(
            ranked,
            tune_gold
        )

        records.append({
            "alpha": alpha,
            **metrics(
                ranks,
                tune_base
            )
        })

    selected = max(
        records,
        key=lambda r: (
            r["R@10"],
            -r["alpha"]
        )
    )

    model = fit_ranker(
        Xt,
        np.arange(len(Xt))
    )

    model.booster_.save_model(
        str(OUT / f"{name}.txt")
    )

    scores = predict(model, Xh)

    assert np.isfinite(scores).all()

    direct_ranked = rank_scores(
        ids, scores
    )

    direct = ranks_of(
        direct_ranked,
        gold
    )

    final_ranked = fuse(
        ids,
        scores,
        hold_reference,
        selected["alpha"]
    )

    final = ranks_of(
        final_ranked,
        gold
    )

    report = {
        "model": name,
        "features": Xt.shape[-1],
        "tune_selection": selected,
        "holdout_direct": metrics(
            direct, hold_base
        ),
        "holdout_fused": metrics(
            final, hold_base
        )
    }

    reports.append(report)

    rank_bank.extend([
        direct, final
    ])

    saved[f"{name}_tune_oof"] = oof

    saved[f"{name}_scores"] = scores

    saved[f"{name}_direct_ranks"] = direct

    saved[f"{name}_fused_ranks"] = final

    saved[f"{name}_ranked"] = final_ranked

    print(json.dumps(
        report,
        indent=2
    ))

    new_names = (
        feature_names
        + [
            x + "_z"
            for x in feature_names
        ]
    )

    if name == "control":

        names = tune[
            "feature_names"
        ].tolist()

    elif name == "discriminative_only":

        names = new_names

    else:

        names = (
            tune["feature_names"].tolist()
            + new_names
        )

    importance = (
        model.booster_.feature_importance(
            importance_type="gain"
        )
    )

    print("\nTOP FEATURE IMPORTANCE")

    for j in np.argsort(
        -importance
    )[:15]:

        print(
            names[j],
            round(
                float(importance[j]),
                3
            )
        )

old_oracle = v176["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

new_oracle = np.minimum(
    old_oracle,
    oracle
)

oracle_report = {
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

print("\n===== V180 FINAL COMPARISON =====")

for report in reports:

    print(json.dumps(report))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_report,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    baseline_ranks=hold_base,
    reference_ranked=hold_reference,
    feature_names=np.asarray(feature_names),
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
        "baseline": metrics(
            hold_base, hold_base
        ),
        "results": reports,
        "global_oracle": oracle_report,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Original checkpoints unchanged.")
print("Development evaluation only.")
print("No Kaggle submission generated.")
