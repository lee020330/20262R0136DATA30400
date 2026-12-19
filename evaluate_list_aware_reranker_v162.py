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

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "list_aware_reranker_v162"
OUT.mkdir(parents=True, exist_ok=True)

TOP = 50
PROTECT = 5
START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

tune_sem = load(
    O / "bidirectional_alignment_v153/tune_features.npz"
)

hold_sem = load(
    O / "bidirectional_alignment_v153/holdout_features.npz"
)

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

assert np.array_equal(
    tune_sem["feature_names"],
    hold_sem["feature_names"]
)

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

for d, s in [
    (tune, tune_sem),
    (hold, hold_sem)
]:

    assert np.array_equal(
        d["ids"], s["ids"]
    )

    assert np.array_equal(
        d["global_indices"],
        s["global_indices"]
    )

    assert d["mask"].all()

def clean(x):

    return np.nan_to_num(
        x.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

def zscore(x):

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

def ordinal_rank(x):

    order = np.argsort(
        -x,
        axis=1,
        kind="stable"
    )

    return (
        np.argsort(
            order,
            axis=1,
            kind="stable"
        ) + 1
    ).astype(np.float32)

def ranks_of(ids, gold):

    hits = ids == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

raw_names = [
    str(x)
    for x in tune["feature_names"]
]

semantic_names = [
    str(x)
    for x in tune_sem["feature_names"]
]

selected_raw = [
    "title_query_coverage",
    "full_query_coverage",
    "feature_query_coverage",
    "description_query_coverage",
    "rare_query_coverage",
    "numeric_query_coverage",
    "model_query_coverage"
]

selected_raw = [
    x for x in selected_raw
    if x in raw_names
]

selected_sem = [
    "forward_best_mean",
    "bidirectional_mean",
    "relative_bidirectional_mean",
    "relative_win_fraction"
]

selected_sem = [
    x for x in selected_sem
    if x in semantic_names
]

print("===== V162 FEATURE SOURCES =====")
print("Raw:", selected_raw)
print("Semantic:", selected_sem)

def prepare(d, semantic, base_key):

    ids = d["ids"]
    gold = d["gold"].reshape(-1)

    raw = clean(d["features"])
    sem = clean(semantic["features"])

    ce = clean(d["ce"])
    retrieval = clean(d["retrieval"])
    combined = clean(d[base_key])

    assert np.isfinite(combined).all()

    n, k = ids.shape

    order = np.argsort(
        -combined,
        axis=1,
        kind="stable"
    )

    top_idx = order[:, :TOP]

    ranked_ids = np.take_along_axis(
        ids,
        order,
        axis=1
    )

    base_ranks = ranks_of(
        ranked_ids,
        gold
    )

    signals = {
        "ce": ce,
        "retrieval": retrieval,
        "combined": combined
    }

    for name in selected_raw:

        signals[name] = raw[
            :, :, raw_names.index(name)
        ]

    for name in selected_sem:

        signals[name] = sem[
            :, :, semantic_names.index(name)
        ]

    contextual = []
    context_names = []

    rank_bank = []

    for name, score in signals.items():

        score = clean(score)
        z = zscore(score)
        r = ordinal_rank(score)

        rank_bank.append(r)

        sorted_score = np.take_along_axis(
            z,
            order,
            axis=1
        )

        top10 = sorted_score[:, :10]
        boundary = sorted_score[:, 9:10]

        middle = sorted_score[:, 5:20]

        outside = sorted_score[:, 10:50]

        features = {
            "rank": r / k,
            "rr": 1.0 / r,
            "boundary_gap": z - boundary,
            "top10_mean_gap":
                z - top10.mean(
                    axis=1, keepdims=True
                ),
            "middle_mean_gap":
                z - middle.mean(
                    axis=1, keepdims=True
                ),
            "outside_mean_gap":
                z - outside.mean(
                    axis=1, keepdims=True
                ),
            "top10_max_gap":
                z - top10.max(
                    axis=1, keepdims=True
                )
        }

        for suffix, value in features.items():

            contextual.append(value)
            context_names.append(
                f"{name}_{suffix}"
            )

    rank_tensor = np.stack(
        rank_bank,
        axis=2
    )

    agreement = {
        "mean_rank":
            rank_tensor.mean(axis=2) / k,
        "best_rank":
            rank_tensor.min(axis=2) / k,
        "worst_rank":
            rank_tensor.max(axis=2) / k,
        "rank_std":
            rank_tensor.std(axis=2) / k,
        "rr_mean":
            (1.0 / rank_tensor).mean(axis=2),
        "top5_agreement":
            (rank_tensor <= 5).mean(axis=2),
        "top10_agreement":
            (rank_tensor <= 10).mean(axis=2),
        "top20_agreement":
            (rank_tensor <= 20).mean(axis=2),
        "top30_agreement":
            (rank_tensor <= 30).mean(axis=2)
    }

    for name, value in agreement.items():

        contextual.append(value)
        context_names.append(name)

    context = np.stack(
        contextual,
        axis=2
    ).astype(np.float32)

    rank_position = np.broadcast_to(
        np.arange(1, TOP + 1)[None, :],
        (n, TOP)
    ).astype(np.float32)

    position = np.stack([
        rank_position / TOP,
        1.0 / rank_position,
        np.log1p(rank_position)
    ], axis=2)

    def take(x):

        return np.take_along_axis(
            x,
            top_idx[:, :, None],
            axis=1
        )

    raw_top = take(raw)

    sem_top = take(
        np.concatenate([
            sem,
            zscore(sem)
        ], axis=2)
    )

    context_top = take(context)

    top_scores = np.take_along_axis(
        combined,
        top_idx,
        axis=1
    )

    top_ids = ranked_ids[:, :TOP]

    labels = (
        top_ids == gold[:, None]
    ).astype(np.int32)

    matrices = {
        "control": raw_top,
        "semantic": np.concatenate([
            raw_top,
            sem_top
        ], axis=2),
        "list_aware": np.concatenate([
            raw_top,
            sem_top,
            position,
            context_top
        ], axis=2)
    }

    for X in matrices.values():

        assert np.isfinite(X).all()

    return {
        "matrices": matrices,
        "ids": top_ids,
        "all_ranked_ids": ranked_ids,
        "gold": gold,
        "labels": labels,
        "base_ranks": base_ranks,
        "base_scores": top_scores,
        "context_names": context_names
    }

tr = prepare(
    tune,
    tune_sem,
    "combined_oof"
)

va = prepare(
    hold,
    hold_sem,
    "combined_scores"
)

assert tr["context_names"] == va["context_names"]

baseline = va["base_ranks"]

def evaluate(ranks):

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

def rank_scores(scores, protect):

    n = len(scores)

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (n, protect)
    )

    tail = np.argsort(
        -scores[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    order = np.concatenate(
        [prefix, tail],
        axis=1
    )

    ranked = np.concatenate([
        np.take_along_axis(
            va["ids"],
            order,
            axis=1
        ),
        va["all_ranked_ids"][:, TOP:]
    ], axis=1)

    ranks = ranks_of(
        ranked,
        va["gold"]
    )

    return ranks, ranked

print("\n===== V162 BASELINE =====")
print(json.dumps(
    evaluate(baseline),
    indent=2
))

valid = np.flatnonzero(
    tr["labels"].any(axis=1)
)

base_train_ranks = tr["base_ranks"]

boundary_weights = np.ones(
    len(base_train_ranks),
    dtype=np.float32
)

boundary_weights[
    base_train_ranks <= 5
] = 0.5

boundary_weights[
    (base_train_ranks >= 6)
    & (base_train_ranks <= 20)
] = 2.0

boundary_weights[
    (base_train_ranks >= 21)
    & (base_train_ranks <= 50)
] = 1.5

configs = [
    ("control", False),
    ("semantic", False),
    ("list_aware", False),
    ("list_aware", True)
]

results = []
saved = {}
rank_bank = [baseline]

for mode, weighted in configs:

    name = (
        mode + "_boundary"
        if weighted else mode
    )

    Xtr = tr["matrices"][mode]
    Xva = va["matrices"][mode]

    dim = Xtr.shape[2]

    weights = (
        boundary_weights[valid]
        if weighted
        else np.ones(
            len(valid),
            dtype=np.float32
        )
    )

    sample_weights = np.repeat(
        weights,
        TOP
    )

    print("\n===== TRAINING:", name, "=====")
    print("Training groups:", len(valid))
    print("Features:", dim)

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
        Xtr[valid].reshape(-1, dim),
        tr["labels"][valid].reshape(-1),
        group=np.full(
            len(valid),
            TOP,
            dtype=np.int32
        ),
        sample_weight=sample_weights
    )

    pred = model.predict(
        Xva.reshape(-1, dim)
    ).reshape(
        len(Xva),
        TOP
    ).astype(np.float32)

    assert np.isfinite(pred).all()

    direct, _ = rank_scores(
        pred,
        protect=0
    )

    fused_score = (
        0.25 * zscore(
            va["base_scores"]
        )
        + 0.75 * zscore(pred)
    )

    fused, ranked = rank_scores(
        fused_score,
        protect=PROTECT
    )

    result = {
        "mode": name,
        "features": dim,
        "direct": evaluate(direct),
        "fused": evaluate(fused)
    }

    results.append(result)

    rank_bank.extend([
        direct,
        fused
    ])

    saved[f"{name}_scores"] = pred
    saved[f"{name}_direct_ranks"] = direct
    saved[f"{name}_fused_ranks"] = fused
    saved[f"{name}_ranked"] = ranked

    model.booster_.save_model(
        str(OUT / f"{name}.txt")
    )

    print(json.dumps(result, indent=2))

print("\n===== V162 MATCHED ABLATION =====")

for result in results:

    print(json.dumps(result))

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

previous = load(
    O / "pairwise_boundary_v157/results.npz"
)

assert np.array_equal(
    previous["gold"],
    hold["gold"]
)

assert np.array_equal(
    previous["global_indices"],
    hold["global_indices"]
)

assert np.array_equal(
    previous["ids"],
    hold["ids"]
)

old_oracle = previous["global_oracle"]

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
    candidates=va["ids"],
    baseline_ranks=baseline,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    context_names=np.asarray(
        tr["context_names"]
    ),
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(baseline),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Development evaluation only.")
