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
O = ROOT / "outputs"
OUT = O / "cached_semantic_v148"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(
    O / "semantic_cache_v147a/aligned_scores.npz"
) as d:
    candidates = d["candidates"].copy()
    gold = d["gold"].reshape(-1).copy()
    groups = d["global_indices"].copy()
    base_ids = d["base_ids"].copy()
    old_hit = d["old_hit"].astype(bool)
    semantic = d["features"].copy()
    names = [str(x) for x in d["feature_names"]]

with np.load(
    O / "expanded_ranker_v146b/expanded_features.npz"
) as d:
    assert np.array_equal(
        candidates, d["candidates"]
    )
    assert np.array_equal(
        groups, d["global_indices"]
    )

    common = d["common"].copy()
    common_names = [
        str(x) for x in d["common_names"]
    ]

with np.load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
) as d:
    original_ids = d["ids"].copy()
    original_gold = d["gold"].copy()
    original_groups = d["global_indices"].copy()

assert np.array_equal(gold, original_gold)
assert np.array_equal(groups, original_groups)

n, width = candidates.shape
OLD = base_ids.shape[1]

assert np.array_equal(
    candidates[:, :OLD], base_ids
)

ce_names = [
    x for x in names
    if x == "original_ce"
    or x.startswith("ce_")
]

ce = np.full(
    (n, width),
    np.nan,
    dtype=np.float32
)

for name in ce_names:

    x = semantic[:, :, names.index(name)]

    overlap = (
        np.isfinite(ce)
        & np.isfinite(x)
    )

    if overlap.any():
        assert np.allclose(
            ce[overlap],
            x[overlap],
            atol=1e-5,
            rtol=1e-5
        ), name

    fill = (
        ~np.isfinite(ce)
        & np.isfinite(x)
    )

    ce[fill] = x[fill]

valid = np.isfinite(ce)

assert valid[:, :OLD].all()

labels = (
    candidates == gold[:, None]
).astype(np.int32)

expanded_hit = labels.any(axis=1)

ce_hit = (
    labels.astype(bool) & valid
).any(axis=1)

new_hit = (
    ~old_hit & ce_hit
)

print("===== V148 CE STATUS =====")
print("Queries:", n)
print("Candidate width:", width)
print("CE evaluated pairs:", int(valid.sum()))
print("CE gold coverage:", int(ce_hit.sum()))
print("New CE gold coverage:", int(new_hit.sum()))

def normalize(x, mask):

    x = np.asarray(x, dtype=np.float64)

    good = (
        np.isfinite(x)
        & mask
    )

    count = np.maximum(
        good.sum(axis=1, keepdims=True),
        1
    )

    mu = (
        np.where(good, x, 0).sum(
            axis=1, keepdims=True
        ) / count
    )

    centered = np.where(
        good,
        x - mu,
        0
    )

    std = np.sqrt(
        (centered ** 2).sum(
            axis=1, keepdims=True
        ) / count
    )

    z = centered / (std + 1e-8)

    return np.where(
        good,
        np.clip(z, -10, 10),
        np.nan
    ).astype(np.float32)

def get_ranks(ranked_ids):

    hit = ranked_ids == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        width + 1
    )

base_ranks = get_ranks(base_ids)

assert np.isclose(
    np.mean(base_ranks <= 10),
    0.719
)

def evaluate(ranks):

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
            f"R@{k}": float(np.mean(ranks <= k))
            for k in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "new_candidate_top10": int(
            ((~old_hit) & (ranks <= 10)).sum()
        ),
        "new_candidate_top50": int(
            ((~old_hit) & (ranks <= 50)).sum()
        )
    }

def rank_candidates(score, protect=0):

    x = np.where(
        valid & np.isfinite(score),
        score,
        -np.inf
    ).copy()

    if protect:
        x[:, :protect] = -np.inf

    order = np.argsort(
        -x,
        axis=1,
        kind="stable"
    )

    if protect:
        prefix = np.broadcast_to(
            np.arange(protect)[None, :],
            (n, protect)
        )

        order = np.concatenate([
            prefix,
            order[:, :width - protect]
        ], axis=1)

    ranked = np.take_along_axis(
        candidates, order, axis=1
    )

    ranked_valid = np.take_along_axis(
        valid, order, axis=1
    )

    return np.where(
        ranked_valid,
        ranked,
        -1
    )

ce_z = normalize(ce, valid)

ce_order = np.argsort(
    -np.where(valid, ce, -np.inf),
    axis=1,
    kind="stable"
)

ce_rank = np.argsort(
    ce_order, axis=1
) + 1

ce_rr = np.where(
    valid,
    1.0 / ce_rank,
    np.nan
).astype(np.float32)

ce_top = np.max(
    np.where(valid, ce, -np.inf),
    axis=1,
    keepdims=True
)

ce_gap = np.where(
    valid,
    ce - ce_top,
    np.nan
)

semantic_idx = [
    j for j, name in enumerate(names)
    if name not in ce_names
]

semantic_names = [
    names[j] for j in semantic_idx
]

semantic_core = semantic[:, :, semantic_idx]

semantic_z = np.stack([
    normalize(
        semantic_core[:, :, j],
        valid
    )
    for j in range(semantic_core.shape[2])
], axis=2)

common_z = np.stack([
    normalize(common[:, :, j], valid)
    for j in range(common.shape[2])
], axis=2)

ce_features = np.stack([
    ce,
    ce_z,
    ce_rr,
    ce_gap
], axis=2).astype(np.float32)

X_core = np.concatenate([
    ce_features,
    semantic_core,
    semantic_z
], axis=2).astype(np.float32)

X_full = np.concatenate([
    X_core,
    common,
    common_z
], axis=2).astype(np.float32)

core_names = [
    "merged_ce",
    "merged_ce_z",
    "merged_ce_rr",
    "merged_ce_gap"
] + semantic_names + [
    x + "_z" for x in semantic_names
]

full_names = core_names + common_names + [
    x + "_z" for x in common_names
]

matrices = {
    "semantic_core": X_core,
    "semantic_full": X_full
}

feature_names = {
    "semantic_core": core_names,
    "semantic_full": full_names
}

print("\n===== FEATURE STATUS =====")

for mode, x in matrices.items():
    print(mode, x.shape)

def mean_available(matrices):

    stack = np.stack(
        matrices,
        axis=2
    )

    good = np.isfinite(stack)

    return (
        np.where(good, stack, 0).sum(axis=2)
        / np.maximum(good.sum(axis=2), 1)
    )

dense = mean_available([
    normalize(
        semantic[:, :, names.index(name)],
        valid
    )
    for name in [
        "V101_rrf",
        "V102_rrf",
        "V103_rrf"
    ]
])

sparse_idx = [
    j for j, name in enumerate(names)
    if name.startswith(
        ("V111", "V112", "V113", "V114")
    )
    and name.endswith("_rrf")
]

sparse_score = mean_available([
    normalize(semantic[:, :, j], valid)
    for j in sparse_idx
])

anchor = normalize(
    semantic[:, :, names.index(
        "anchored_prf_score"
    )],
    valid
)

anchor = np.nan_to_num(
    anchor,
    nan=0.0
)

ce_filled = np.nan_to_num(
    ce_z,
    nan=-100.0
)

fusion = (
    ce_filled
    + 0.5 * dense
    + 0.25 * sparse_score
    + 0.25 * anchor
)

print("\n===== CE AND FIXED FUSION =====")

for mode, score in [
    ("ce_only", ce_filled),
    ("ce_fixed_fusion", fusion)
]:
    for protect in [0, 5]:

        ranked = rank_candidates(
            score, protect
        )

        print(json.dumps({
            "mode": mode,
            "protect_top": protect,
            **evaluate(get_ranks(ranked))
        }))

splitter = GroupKFold(n_splits=5)

folds = list(
    splitter.split(
        candidates,
        groups=gold
    )
)

oof = {}
importance = {}

for mode, matrix in matrices.items():

    pred = np.full(
        (n, width),
        np.nan,
        dtype=np.float32
    )

    imp = np.zeros(
        matrix.shape[2]
    )

    for fold, (tr, va) in enumerate(
        folds, 1
    ):

        xs = []
        ys = []
        gs = []

        for i in tr:

            m = valid[i]

            if not labels[i, m].any():
                continue

            xs.append(matrix[i, m])
            ys.append(labels[i, m])
            gs.append(int(m.sum()))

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
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=4,
            verbosity=-1
        )

        model.fit(
            np.concatenate(xs),
            np.concatenate(ys),
            group=gs
        )

        for i in va:
            pred[i, valid[i]] = model.predict(
                matrix[i, valid[i]]
            )

        imp += model.booster_.feature_importance(
            importance_type="gain"
        )

        print("Mode:", mode, "Fold:", fold)

    oof[mode] = pred
    importance[mode] = imp

score_bank = {
    "ce_only": ce_filled,
    "ce_fixed_fusion": fusion
}

for mode, pred in oof.items():

    z = normalize(pred, valid)

    for alpha in [0.5, 0.75, 1.0]:

        score_bank[
            f"{mode}_alpha{alpha}"
        ] = (
            (1 - alpha) * ce_filled
            + alpha * np.nan_to_num(
                z, nan=-100.0
            )
        )

print("\n===== SEMANTIC RERANKING RESULTS =====")

results = []
rank_bank = [base_ranks]

for name, score in score_bank.items():

    for protect in [0, 5]:

        ranked = rank_candidates(
            score,
            protect
        )

        ranks = get_ranks(ranked)

        result = {
            "mode": name,
            "protect_top": protect,
            **evaluate(ranks)
        }

        results.append(result)
        rank_bank.append(ranks)

        print(json.dumps(result))

def selective_promotion(
    score,
    max_swaps,
    margin,
    scope
):

    score = normalize(
        score,
        valid
    )

    output = np.full(
        (n, width),
        -1,
        dtype=np.int32
    )

    changed = np.zeros(
        n, dtype=np.int32
    )

    for i in range(n):

        top = list(range(10))

        pool = np.flatnonzero(
            valid[i]
            & np.isfinite(score[i])
        )

        lower = (
            OLD if scope == "new_only"
            else 10
        )

        pool = pool[pool >= lower]

        pool = pool[
            np.argsort(
                -score[i, pool],
                kind="stable"
            )
        ]

        for candidate in pool:

            if changed[i] >= max_swaps:
                break

            worst = min(
                range(5, 10),
                key=lambda p: score[i, top[p]]
            )

            delta = (
                score[i, candidate]
                - score[i, top[worst]]
            )

            if delta <= margin:
                break

            top[worst] = int(candidate)
            changed[i] += 1

        top_set = set(top)

        rest = [
            j for j in range(width)
            if j not in top_set
            and valid[i, j]
        ]

        order = np.asarray(
            top + rest,
            dtype=np.int32
        )

        output[i, :len(order)] = (
            candidates[i, order]
        )

    return output, changed

print("\n===== SELECTIVE PROMOTION =====")

promotion_results = []

trial_configs = [{
    "mode": "baseline",
    "scope": "none",
    "max_swaps": 0,
    "margin": 0.0
}]

trial_ranks = [base_ranks]

for name, score in score_bank.items():

    for scope in [
        "new_only",
        "all_candidates"
    ]:

        for swaps in [1, 2, 3]:

            for margin in [
                0.0,
                0.5,
                1.0,
                1.5
            ]:

                ranked, changed = (
                    selective_promotion(
                        score,
                        swaps,
                        margin,
                        scope
                    )
                )

                ranks = get_ranks(ranked)

                config = {
                    "mode": name,
                    "scope": scope,
                    "max_swaps": swaps,
                    "margin": margin
                }

                result = {
                    **config,
                    "modified_queries": int(
                        (changed > 0).sum()
                    ),
                    **evaluate(ranks)
                }

                promotion_results.append(
                    result
                )

                trial_configs.append(config)
                trial_ranks.append(ranks)
                rank_bank.append(ranks)

promotion_results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

for row in promotion_results[:15]:
    print(json.dumps(row))

print("\n===== BEST NEW-ONLY PROMOTION =====")

new_only = [
    x for x in promotion_results
    if x["scope"] == "new_only"
]

print(json.dumps(
    new_only[0], indent=2
))

print("\n===== PROMOTION CV SELECTION =====")

trial_matrix = np.column_stack(
    trial_ranks
)

cv_ranks = base_ranks.copy()

for fold, (tr, va) in enumerate(
    folds, 1
):

    recall = (
        trial_matrix[tr] <= 10
    ).mean(axis=0)

    best = int(np.argmax(recall))

    cv_ranks[va] = trial_matrix[
        va, best
    ]

    print(
        "Fold:", fold,
        trial_configs[best]
    )

print(json.dumps(
    evaluate(cv_ranks),
    indent=2
))

print("\n===== NEW GOLD CE RANK =====")

new_gold_positions = np.where(
    labels.astype(bool) & valid,
    ce_rank,
    width + 1
).min(axis=1)

for k in [5, 10, 20, 30, 50, 100, 200]:

    count = int(
        (
            new_hit
            & (new_gold_positions <= k)
        ).sum()
    )

    print(
        "CE rank <=", k,
        "New gold:", count
    )

print("\n===== FEATURE IMPORTANCE =====")

for mode, imp in importance.items():

    print("Mode:", mode)

    for j in np.argsort(-imp)[:20]:

        print(
            feature_names[mode][j],
            round(float(imp[j]), 4)
        )

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V148 DIAGNOSTIC ORACLE =====")

print(json.dumps(
    evaluate(oracle),
    indent=2
))

print("\n===== MISSING CE SHORTLIST =====")

missing_ce_gold = (
    ~old_hit
    & expanded_hit
    & ~ce_hit
)

print(
    "New gold without CE:",
    int(missing_ce_gold.sum())
)

shortlist_path = (
    O
    / "shortlist_diagnosis_v147b"
    / "shortlists.npz"
)

with np.load(shortlist_path) as d:

    assert np.array_equal(
        candidates, d["candidates"]
    )
    assert np.array_equal(
        groups, d["global_indices"]
    )
    assert np.array_equal(
        gold, d["gold"]
    )

    shortlist_methods = [
        "anchored_prf_order",
        "oof_common_500",
        "oof_hybrid_500"
    ]

    miss_results = []

    for method in shortlist_methods:

        ranking = d[method]

        for budget in [5, 10, 20, 30, 50, 100]:

            selected = np.full(
                (n, budget),
                -1,
                dtype=np.int32
            )

            for i in range(n):

                available_ids = set(
                    candidates[i, valid[i]].tolist()
                )

                row = [
                    int(item)
                    for item in ranking[i]
                    if item >= 0
                    and item not in available_ids
                ][:budget]

                selected[i, :len(row)] = row

            hit = (
                selected == gold[:, None]
            ).any(axis=1)

            result = {
                "method": method,
                "budget": budget,
                "gpu_pairs": int(
                    (selected >= 0).sum()
                ),
                "missing_ce_gold_covered": int(
                    (hit & missing_ce_gold).sum()
                ),
                "total_ce_gold_if_scored": int(
                    (ce_hit | hit).sum()
                )
            }

            miss_results.append(result)
            print(json.dumps(result))

np.savez_compressed(
    OUT / "results.npz",
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    ce=ce,
    ce_available=valid,
    base_ranks=base_ranks,
    oracle_ranks=oracle,
    cv_ranks=cv_ranks,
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
        "baseline": evaluate(base_ranks),
        "reranking": results,
        "promotion": promotion_results,
        "cv_selection": evaluate(cv_ranks),
        "oracle": evaluate(oracle),
        "missing_ce_shortlists": miss_results
    }, f, indent=2)

print("\nSaved:", OUT)
print("Development evaluation only.")
print("Independent evaluation required.")
