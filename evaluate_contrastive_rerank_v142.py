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
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT
    / "outputs/independent_evidence_v121e2"
    / "fixed_holdout.npz"
)

OUT = ROOT / "outputs/contrastive_rerank_v142"
OUT.mkdir(parents=True, exist_ok=True)

d = np.load(SOURCE, allow_pickle=True)

ids = d["ids"]
gold = d["gold"].reshape(-1)
mask = d["mask"].astype(bool)
raw = np.asarray(d["features"], dtype=np.float32)
base = np.asarray(d["combined_scores"], dtype=np.float64)

names = [
    x.decode() if isinstance(x, bytes) else str(x)
    for x in d["feature_names"]
]

n, k = ids.shape

assert raw.shape[:2] == ids.shape
assert raw.shape[2] == len(names)
assert k >= 50

raw = np.where(np.isfinite(raw), raw, 0.0)

base = np.where(
    mask & np.isfinite(base),
    base,
    -1e9
)

order = np.argsort(
    -base,
    axis=1,
    kind="stable"
)

TOP = 50

top_idx = order[:, :TOP]

top_ids = np.take_along_axis(
    ids, top_idx, axis=1
)

top_mask = np.take_along_axis(
    mask, top_idx, axis=1
)

top_base = np.take_along_axis(
    base, top_idx, axis=1
)

top_raw = np.take_along_axis(
    raw,
    top_idx[:, :, None],
    axis=1
)

labels = (
    (top_ids == gold[:, None])
    & top_mask
).astype(np.int32)

selected_names = [
    "ce_z",
    "retrieval_z",
    "ce_rr",
    "retrieval_rr",
    "agreement_top10",
    "agreement_top20",
    "title_idf_match",
    "title_query_coverage",
    "title_review_max",
    "title_review_agreement",
    "full_idf_match",
    "full_query_coverage",
    "full_review_agreement",
    "feature_query_coverage",
    "description_query_coverage",
    "rare_match_idf",
    "rare_query_coverage",
    "numeric_query_coverage",
    "model_query_coverage",
    "model_product_coverage",
    "model_no_overlap"
]

selected_names = [
    x for x in selected_names
    if x in names
]

selected_idx = [
    names.index(x)
    for x in selected_names
]

evidence = top_raw[:, :, selected_idx]

def masked_mean(x, m):
    count = np.maximum(
        m.sum(axis=1, keepdims=True),
        1
    )
    return (
        np.where(m[:, :, None], x, 0).sum(axis=1)
        / count
    )[:, None, :]

def masked_max(x, m):
    result = np.max(
        np.where(m[:, :, None], x, -np.inf),
        axis=1,
        keepdims=True
    )

    return np.where(
        np.isfinite(result),
        result,
        0.0
    )

rank = np.broadcast_to(
    np.arange(1, TOP + 1)[None, :],
    (n, TOP)
).astype(np.float32)

inside10 = top_mask & (rank <= 10)
outside10 = top_mask & (rank > 10)

boundary = top_raw[:, 9:10, selected_idx]

boundary_mean = masked_mean(
    evidence[:, 5:20],
    top_mask[:, 5:20]
)

top10_mean = masked_mean(
    evidence,
    inside10
)

outside_mean = masked_mean(
    evidence,
    outside10
)

top10_best = masked_max(
    evidence,
    inside10
)

all_mean = masked_mean(
    evidence,
    top_mask
)

all_std = np.sqrt(
    masked_mean(
        (evidence - all_mean) ** 2,
        top_mask
    )
)

relative_z = (
    (evidence - all_mean)
    / (all_std + 1e-5)
)

relative_z = np.clip(
    relative_z,
    -10,
    10
)

feature_blocks = [
    top_raw,
    (rank / TOP)[:, :, None],
    (1 / rank)[:, :, None],
    np.clip(
        top_base - top_base[:, 9:10],
        -100,
        100
    )[:, :, None],
    evidence - boundary,
    evidence - boundary_mean,
    evidence - top10_mean,
    evidence - outside_mean,
    evidence - top10_best,
    relative_z
]

X = np.concatenate(
    feature_blocks,
    axis=2
).astype(np.float32)

X = np.where(
    np.isfinite(X),
    X,
    0.0
)

feature_names = (
    names
    + [
        "base_rank_norm",
        "base_reciprocal_rank",
        "base_boundary_margin"
    ]
    + [
        f"{prefix}_{name}"
        for prefix in [
            "vs_rank10",
            "vs_boundary_mean",
            "vs_top10_mean",
            "vs_outside_mean",
            "vs_top10_best",
            "relative_z"
        ]
        for name in selected_names
    ]
)

assert X.shape[2] == len(feature_names)

groups = np.asarray(
    d["global_indices"]
    if "global_indices" in d.files
    else np.arange(n)
).reshape(-1)

if len(groups) != n:
    groups = np.arange(n)

def make_training(rows, matrix):
    xx = []
    yy = []
    group_sizes = []

    for i in rows:
        valid = top_mask[i]

        if labels[i, valid].sum() == 0:
            continue

        if valid.sum() < 2:
            continue

        xx.append(matrix[i, valid])
        yy.append(labels[i, valid])
        group_sizes.append(int(valid.sum()))

    return (
        np.concatenate(xx, axis=0),
        np.concatenate(yy, axis=0),
        group_sizes
    )

splitter = GroupKFold(n_splits=5)

oof = {
    "pointwise_features": np.zeros(
        (n, TOP), dtype=np.float32
    ),
    "contrastive_features": np.zeros(
        (n, TOP), dtype=np.float32
    )
}

importance = np.zeros(X.shape[2])

for fold, (tr, va) in enumerate(
    splitter.split(X, groups=groups),
    1
):

    for mode, matrix in [
        ("pointwise_features", top_raw),
        ("contrastive_features", X)
    ]:

        xt, yt, gt = make_training(
            tr, matrix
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
            min_child_samples=60,
            reg_alpha=1.0,
            reg_lambda=5.0,
            colsample_bytree=0.75,
            random_state=42,
            n_jobs=4,
            verbosity=-1
        )

        model.fit(
            xt,
            yt,
            group=gt
        )

        pred = model.predict(
            matrix[va].reshape(
                -1, matrix.shape[2]
            )
        ).reshape(len(va), TOP)

        oof[mode][va] = pred

        if mode == "contrastive_features":
            importance += (
                model.booster_
                .feature_importance(
                    importance_type="gain"
                )
            )

    print(
        "Fold", fold,
        "train queries:", len(tr),
        "validation queries:", len(va)
    )

def normalize(scores, valid):
    count = np.maximum(
        valid.sum(axis=1, keepdims=True),
        1
    )

    mean = (
        np.where(valid, scores, 0).sum(
            axis=1, keepdims=True
        ) / count
    )

    centered = np.where(
        valid, scores - mean, 0
    )

    std = np.sqrt(
        (centered ** 2).sum(
            axis=1, keepdims=True
        ) / count
    )

    return np.where(
        valid,
        centered / (std + 1e-8),
        -1e9
    )

def get_rank(ranked_ids, ranked_mask):
    hit = (
        (ranked_ids == gold[:, None])
        & ranked_mask
    )

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        k + 1
    )

base_ids = np.take_along_axis(
    ids, order, axis=1
)

base_mask = np.take_along_axis(
    mask, order, axis=1
)

base_ranks = get_rank(
    base_ids,
    base_mask
)

def evaluate(ranks):
    result = {
        f"R@{j}": float(
            np.mean(ranks <= j)
        )
        for j in [
            1, 5, 10, 20, 30, 50, 100
        ]
    }

    gain = (
        (base_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (base_ranks <= 10)
        & (ranks > 10)
    )

    result.update({
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    })

    return result

base_z = normalize(
    top_base, top_mask
)

results = []
trial_ranks = []

for mode, pred in oof.items():

    pred_z = normalize(
        pred, top_mask
    )

    for alpha in [
        0.15, 0.3, 0.5, 0.75, 1.0
    ]:

        mixed = (
            (1 - alpha) * base_z
            + alpha * pred_z
        )

        mixed = np.where(
            top_mask, mixed, -1e9
        )

        for protect in [0, 3, 5]:

            local_order = np.argsort(
                -mixed[:, protect:],
                axis=1,
                kind="stable"
            ) + protect

            if protect:
                prefix = np.broadcast_to(
                    np.arange(protect)[None, :],
                    (n, protect)
                )

                local_order = np.concatenate(
                    [prefix, local_order],
                    axis=1
                )

            new_top = np.take_along_axis(
                top_idx,
                local_order,
                axis=1
            )

            final_order = np.concatenate(
                [new_top, order[:, TOP:]],
                axis=1
            )

            final_ids = np.take_along_axis(
                ids, final_order, axis=1
            )

            final_mask = np.take_along_axis(
                mask, final_order, axis=1
            )

            ranks = get_rank(
                final_ids,
                final_mask
            )

            result = {
                "mode": mode,
                "alpha": alpha,
                "protect_top": protect,
                **evaluate(ranks)
            }

            results.append(result)
            trial_ranks.append(ranks)

print("\n===== V142 BASELINE =====")
print(json.dumps(
    evaluate(base_ranks),
    indent=2
))

sorted_results = sorted(
    results,
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

print("\n===== V142 BEST POINTWISE =====")

print(json.dumps(
    next(
        x for x in sorted_results
        if x["mode"] == "pointwise_features"
    ),
    indent=2
))

print("\n===== V142 BEST CONTRASTIVE =====")

print(json.dumps(
    next(
        x for x in sorted_results
        if x["mode"] == "contrastive_features"
    ),
    indent=2
))

print("\n===== MATCHED ABLATION =====")

for mode in oof:

    matched = next(
        x for x in results
        if x["mode"] == mode
        and x["alpha"] == 0.3
        and x["protect_top"] == 5
    )

    print(json.dumps(matched))

print("\n===== V142 DIAGNOSTIC ORACLE =====")

oracle = np.minimum(
    base_ranks,
    np.min(np.stack(trial_ranks), axis=0)
)

print(json.dumps(
    evaluate(oracle),
    indent=2
))

print("\n===== FEATURE IMPORTANCE =====")

for j in np.argsort(-importance)[:30]:
    print(
        feature_names[j],
        round(float(importance[j]), 4)
    )

print("\n===== TOP 10 TRIALS =====")

for x in sorted_results[:10]:
    print(json.dumps(x))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    mask=mask,
    top_idx=top_idx,
    top_ids=top_ids,
    top_mask=top_mask,
    base_ranks=base_ranks,
    oracle_ranks=oracle,
    pointwise_oof=oof["pointwise_features"],
    contrastive_oof=oof["contrastive_features"],
    feature_names=np.asarray(feature_names),
    feature_importance=importance
)

with open(OUT / "summary.json", "w") as f:
    json.dump(sorted_results, f, indent=2)

print("\nSaved:", OUT)
print("Diagnostic OOF sweep.")
print("Independent validation is required.")
