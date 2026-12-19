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
OUT = O / "supervised_stacking_v176"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 42
ALPHAS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v172 = load(
    O / "large_scale_lexical_v172/results.npz"
)

v173 = load(
    O / "large_scale_dense_v173/results.npz"
)

v175 = load(
    O / "full_corpus_dense_v175/results.npz"
)

ids = hold["ids"]
gold = hold["gold"].reshape(-1)
groups = hold["global_indices"].reshape(-1)

for d in [v171, v172, v173, v175]:

    assert np.array_equal(
        d["ids"], ids
    )

    assert np.array_equal(
        d["gold"].reshape(-1), gold
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        groups
    )

assert not np.intersect1d(
    tune["global_indices"],
    groups
).size

assert not np.intersect1d(
    tune["gold"],
    gold
).size

assert tune["mask"].all()
assert hold["mask"].all()

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

lexical_tune = load(
    O / "large_scale_lexical_v172/tune_features.npz"
)

assert np.array_equal(
    lexical_tune["ids"],
    tune["ids"]
)

assert np.array_equal(
    lexical_tune["groups"].reshape(-1),
    tune["global_indices"].reshape(-1)
)

def zscore(x):

    x = np.asarray(
        x, dtype=np.float32
    )

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

def rank_score(x):

    order = np.argsort(
        -x, axis=1, kind="stable"
    )

    rank = np.argsort(
        order, axis=1, kind="stable"
    ) + 1

    return -np.log(
        rank.astype(np.float32)
    )

def ranks_of(ranked, labels):

    hit = ranked == labels.reshape(-1, 1)

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

def order_scores(candidate_ids, scores):

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    return np.take_along_axis(
        candidate_ids,
        order,
        axis=1
    )

def metrics(ranks, reference):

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
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [
                1, 5, 10, 20, 30,
                50, 100, 300, 500
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

tune_reference = order_scores(
    tune["ids"],
    tune["combined_oof"]
)

hold_reference = v171["best_ranked"]

tune_gold = tune["gold"].reshape(-1)

tune_baseline = ranks_of(
    tune_reference,
    tune_gold
)

hold_baseline = ranks_of(
    hold_reference,
    gold
)

assert np.isclose(
    (hold_baseline <= 10).mean(),
    0.740
)

def align_features(
    source_ids,
    source_features,
    target_ids
):

    assert len(source_ids) == len(target_ids)

    result = np.full(
        (
            *target_ids.shape,
            source_features.shape[-1]
        ),
        np.nan,
        dtype=np.float32
    )

    for i in range(len(target_ids)):

        lookup = {
            int(pid): j
            for j, pid in enumerate(target_ids[i])
        }

        for j, pid in enumerate(source_ids[i]):

            col = lookup.get(int(pid))

            if col is not None:

                result[i, col] = (
                    source_features[i, j]
                )

    return result

def normalize_missing(x):

    finite = np.isfinite(x)

    count = finite.sum(
        axis=1,
        keepdims=True
    ).clip(min=1)

    mean = np.where(
        finite, x, 0
    ).sum(
        axis=1,
        keepdims=True
    ) / count

    diff = np.where(
        finite, x - mean, 0
    )

    std = np.sqrt(
        (diff ** 2).sum(
            axis=1,
            keepdims=True
        ) / count
    )

    return np.where(
        finite,
        diff / (std + 1e-8),
        np.nan
    ).astype(np.float32)

def build_features(data, split):

    candidate_ids = data["ids"]

    original = data["features"].astype(
        np.float32
    )

    parts = [original]

    names = [
        str(x)
        for x in data["feature_names"]
    ]

    suffix = (
        "tune_scores"
        if split == "tune"
        else "holdout_scores"
    )

    score_bank = {}

    for name in [
        "train_3000",
        "train_18000"
    ]:

        score_bank[
            f"lexical_{name}"
        ] = v172[f"{name}_{suffix}"]

    for name in [
        "initial",
        "train_3000",
        "train_18000"
    ]:

        score_bank[
            f"dense_{name}"
        ] = v173[f"{name}_{suffix}"]

    score_bank["dense_delta_18k"] = (
        score_bank["dense_train_18000"]
        - score_bank["dense_initial"]
    )

    score_bank["dense_delta_3k"] = (
        score_bank["dense_train_3000"]
        - score_bank["dense_initial"]
    )

    score_bank["lexical_delta"] = (
        score_bank["lexical_train_18000"]
        - score_bank["lexical_train_3000"]
    )

    for name, score in score_bank.items():

        assert score.shape == candidate_ids.shape
        assert np.isfinite(score).all()

        parts.append(
            np.stack([
                score,
                zscore(score),
                rank_score(score)
            ], axis=2)
        )

        names.extend([
            name,
            name + "_z",
            name + "_logrank"
        ])

    sources = [
        (
            "bidirectional_alignment_v153",
            "late"
        ),
        (
            "multiview_dense_v163",
            "multiview"
        ),
        (
            "attribute_bm25_v164",
            "bm25"
        )
    ]

    for folder, prefix in sources:

        path = (
            O / folder / f"{split}_features.npz"
        )

        d = load(path)

        source_groups = (
            d["global_indices"]
            if "global_indices" in d
            else d["groups"]
        )

        assert np.array_equal(
            source_groups.reshape(-1),
            data["global_indices"].reshape(-1)
        )

        source_ids = (
            d["candidates"]
            if "candidates" in d
            else d["ids"]
        )

        if "gold" in d:

            assert np.array_equal(
                d["gold"].reshape(-1),
                data["gold"].reshape(-1)
            )

        aligned = align_features(
            source_ids,
            d["features"],
            candidate_ids
        )

        aligned[~np.isfinite(aligned)] = np.nan

        source_names = [
            f"{prefix}_{name}"
            for name in d["feature_names"]
        ]

        parts.extend([
            aligned,
            normalize_missing(aligned)
        ])

        names.extend(source_names)

        names.extend([
            name + "_z"
            for name in source_names
        ])

        print(json.dumps({
            "split": split,
            "source": prefix,
            "features": aligned.shape[-1],
            "candidate_coverage": float(
                np.isfinite(aligned)
                .any(axis=2).mean()
            )
        }))

    X = np.concatenate(
        parts, axis=2
    ).astype(np.float32)

    X[~np.isfinite(X)] = np.nan

    return X, names

print("===== V176 FEATURE BUILD =====")

Xtune, names = build_features(
    tune, "tune"
)

Xhold, hold_names = build_features(
    hold, "holdout"
)

assert names == hold_names

D0 = tune["features"].shape[-1]

D1 = D0 + 24

arms = {
    "control": (
        Xtune[:, :, :D0],
        Xhold[:, :, :D0]
    ),

    "large_scale": (
        Xtune[:, :, :D1],
        Xhold[:, :, :D1]
    ),

    "full_stacking": (
        Xtune,
        Xhold
    )
}

print("\n===== V176 DATA STATUS =====")

print(json.dumps({
    "tune_queries": len(tune_gold),
    "holdout_queries": len(gold),
    "control_features": D0,
    "large_scale_features": D1,
    "full_features": len(names),
    "baseline_R10": float(
        (hold_baseline <= 10).mean()
    )
}, indent=2))

labels = (
    tune["ids"] == tune_gold[:, None]
).astype(np.int32)

def fit_ranker(X, rows):

    rows = rows[
        labels[rows].any(axis=1)
    ]

    width = X.shape[1]
    dim = X.shape[2]

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=250,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=100,
        reg_alpha=2.0,
        reg_lambda=10.0,
        colsample_bytree=0.75,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        X[rows].reshape(-1, dim),
        labels[rows].reshape(-1),
        group=[width] * len(rows)
    )

    return model

def predict(model, X):

    scores = model.predict(
        X.reshape(-1, X.shape[-1])
    ).reshape(X.shape[:2])

    assert np.isfinite(scores).all()

    return scores.astype(np.float32)

def fuse(
    candidate_ids,
    scores,
    reference,
    alpha
):

    ranked = reference.copy()

    if alpha == 0:
        return ranked

    for i in range(len(reference)):

        lookup = {
            int(pid): j
            for j, pid in enumerate(candidate_ids[i])
        }

        positions = np.asarray([
            j
            for j, pid in enumerate(reference[i])
            if int(pid) in lookup
        ], dtype=np.int32)

        products = reference[
            i, positions
        ]

        cols = np.asarray([
            lookup[int(pid)]
            for pid in products
        ])

        base_signal = zscore(
            -np.log(
                positions[None, :] + 1
            )
        )[0]

        learned_signal = zscore(
            scores[i, cols][None, :]
        )[0]

        combined = (
            (1.0 - alpha) * base_signal
            + alpha * learned_signal
        )

        mutable = np.flatnonzero(
            positions >= 5
        )

        order = mutable[
            np.argsort(
                -combined[mutable],
                kind="stable"
            )
        ]

        ranked[
            i, positions[mutable]
        ] = products[order]

    return ranked

def select_alpha(scores):

    records = []

    for alpha in ALPHAS:

        ranked = fuse(
            tune["ids"],
            scores,
            tune_reference,
            alpha
        )

        ranks = ranks_of(
            ranked, tune_gold
        )

        records.append({
            "alpha": alpha,
            **metrics(ranks, tune_baseline)
        })

    return max(
        records,
        key=lambda r: (
            r["R@10"],
            -r["alpha"]
        )
    )

results = []
saved = {}
rank_bank = [hold_baseline]

splitter = GroupKFold(
    n_splits=5
)

for name, (Xtr, Xva) in arms.items():

    print("\n===== V176 TRAINING:", name, "=====")

    oof = np.full(
        tune["ids"].shape,
        np.nan,
        dtype=np.float32
    )

    for fold, (tr, va) in enumerate(
        splitter.split(
            Xtr,
            groups=tune_gold
        ),
        1
    ):

        assert not np.intersect1d(
            tune_gold[tr],
            tune_gold[va]
        ).size

        model = fit_ranker(
            Xtr, tr
        )

        oof[va] = predict(
            model, Xtr[va]
        )

        print(json.dumps({
            "model": name,
            "fold": fold,
            "training_queries": len(tr),
            "features": Xtr.shape[-1]
        }), flush=True)

    assert np.isfinite(oof).all()

    selected = select_alpha(oof)

    alpha = selected["alpha"]

    model = fit_ranker(
        Xtr,
        np.arange(len(Xtr))
    )

    model.booster_.save_model(
        str(OUT / f"{name}.txt")
    )

    scores = predict(
        model, Xva
    )

    direct_ranked = order_scores(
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
        alpha
    )

    final = ranks_of(
        final_ranked,
        gold
    )

    report = {
        "model": name,
        "feature_count": Xtr.shape[-1],
        "selected_alpha": alpha,
        "tune_oof_selection": selected,
        "holdout_direct": metrics(
            direct, hold_baseline
        ),
        "holdout_fused": metrics(
            final, hold_baseline
        )
    }

    results.append(report)

    rank_bank.extend([
        direct, final
    ])

    saved[f"{name}_tune_oof"] = oof
    saved[f"{name}_scores"] = scores
    saved[f"{name}_direct_ranks"] = direct
    saved[f"{name}_fused_ranks"] = final
    saved[f"{name}_ranked"] = final_ranked

    importance = model.booster_.feature_importance(
        importance_type="gain"
    )

    important = np.argsort(
        -importance
    )[:15]

    print("\n===== V176 FEATURE IMPORTANCE =====")

    for j in important:

        print(
            names[j],
            round(float(importance[j]), 3)
        )

    print(json.dumps(
        report, indent=2
    ))

old_oracle = v175[
    "global_oracle"
]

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

print("\n===== V176 FINAL COMPARISON =====")

for report in results:

    print(json.dumps(report))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    baseline_ranks=hold_baseline,
    reference_ranked=hold_reference,
    feature_names=np.asarray(names),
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
            hold_baseline,
            hold_baseline
        ),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("New neural network training: No")
print("Development evaluation only.")
