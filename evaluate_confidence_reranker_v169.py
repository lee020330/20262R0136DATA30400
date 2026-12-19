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

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "confidence_reranker_v169"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

base = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

consensus = load(
    O / "model_consensus_v168/results.npz"
)

ids = base["ids"]
gold = base["gold"].reshape(-1)
groups = base["global_indices"].reshape(-1)

N, K = ids.shape

assert base["mask"].all()

assert np.array_equal(
    consensus["ids"], ids
)

assert np.array_equal(
    consensus["gold"].reshape(-1), gold
)

assert np.array_equal(
    consensus["global_indices"].reshape(-1),
    groups
)

reference = consensus["best_ranked"]

assert reference.shape == ids.shape

for i in range(N):
    assert np.array_equal(
        np.sort(reference[i]),
        np.sort(ids[i])
    )

lookup = [
    {
        int(pid): j
        for j, pid in enumerate(row)
    }
    for row in ids
]

def gold_ranks(ranked):

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

baseline = gold_ranks(reference)

assert np.array_equal(
    baseline,
    consensus["best_ranks"]
)

print("===== V169 BASELINE =====")
print("R@10:", float((baseline <= 10).mean()))

source_names = [
    str(x)
    for x in consensus["source_names"]
]

source_ranks = consensus[
    "source_candidate_ranks"
].astype(np.float32)

assert source_ranks.shape[:2] == (N, K)
assert np.isfinite(source_ranks).all()
assert source_ranks.min() >= 1
assert source_ranks.max() <= K

reference_position = np.empty(
    (N, K),
    dtype=np.float32
)

for i in range(N):

    for j, pid in enumerate(reference[i]):

        reference_position[
            i, lookup[i][int(pid)]
        ] = j + 1

source_keep = [
    i for i, name in enumerate(source_names)
    if not name.startswith("expanded")
]

source_ranks = source_ranks[:, :, source_keep]

source_names = [
    source_names[i]
    for i in source_keep
]

M = len(source_names)

print("\n===== V169 SOURCES =====")
print("Models:", M)
print(source_names)

def zscore(x):

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

features = []
feature_names = []

def add(name, value):

    value = np.asarray(
        value,
        dtype=np.float32
    )

    assert value.shape == (N, K)

    features.append(
        np.nan_to_num(
            value,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )
    )

    feature_names.append(name)

add(
    "reference_rank",
    reference_position / K
)

add(
    "reference_logrank",
    np.log1p(reference_position)
)

add(
    "reference_rr",
    1.0 / reference_position
)

add(
    "mean_rank",
    source_ranks.mean(axis=2) / K
)

add(
    "median_rank",
    np.median(source_ranks, axis=2) / K
)

add(
    "best_rank",
    source_ranks.min(axis=2) / K
)

add(
    "worst_rank",
    source_ranks.max(axis=2) / K
)

add(
    "rank_std",
    source_ranks.std(axis=2) / K
)

add(
    "mean_rr",
    (1.0 / source_ranks).mean(axis=2)
)

add(
    "mean_logrank",
    np.log(source_ranks).mean(axis=2)
)

for k in [1, 3, 5, 10, 15, 20, 30]:

    add(
        f"agreement_top{k}",
        (source_ranks <= k).mean(axis=2)
    )

add(
    "mean_reference_gap",
    (
        source_ranks
        - reference_position[:, :, None]
    ).mean(axis=2) / K
)

add(
    "best_reference_gain",
    (
        reference_position
        - source_ranks.min(axis=2)
    ) / K
)

add(
    "rank_disagreement",
    (
        source_ranks.max(axis=2)
        - source_ranks.min(axis=2)
    ) / K
)

for j, name in enumerate(source_names):

    rank = source_ranks[:, :, j]

    add(
        f"{name}_logrank",
        np.log1p(rank)
    )

    add(
        f"{name}_relative_rank",
        (rank - reference_position) / K
    )

    add(
        f"{name}_top10",
        (rank <= 10).astype(np.float32)
    )

for name in [
    "ce",
    "retrieval",
    "combined_scores",
    "evidence_only_scores"
]:

    if name not in base:
        continue

    score = np.asarray(
        base[name],
        dtype=np.float32
    )

    score = np.nan_to_num(
        score,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    add(
        f"{name}_z",
        zscore(score)
    )

    boundary = np.asarray([
        score[
            i, lookup[i][int(reference[i, 9])]
        ]
        for i in range(N)
    ])[:, None]

    add(
        f"{name}_boundary_gap",
        (
            score - boundary
        ) / (
            score.std(
                axis=1, keepdims=True
            ) + 1e-8
        )
    )

raw_names = [
    str(x)
    for x in base["feature_names"]
]

selected = [
    "title_query_coverage",
    "full_query_coverage",
    "feature_query_coverage",
    "description_query_coverage",
    "rare_query_coverage",
    "numeric_query_coverage",
    "model_query_coverage",
    "model_no_overlap"
]

for name in selected:

    if name not in raw_names:
        continue

    value = base["features"][
        :, :, raw_names.index(name)
    ]

    value = np.nan_to_num(
        value,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    add(name, value)
    add(name + "_relative", zscore(value))

X = np.stack(
    features,
    axis=2
).astype(np.float32)

assert np.isfinite(X).all()

eligible = (
    (reference_position <= 30)
    | (source_ranks.min(axis=2) <= 10)
)

labels = (
    ids == gold[:, None]
).astype(np.int32)

print("\n===== V169 FEATURE STATUS =====")

print(json.dumps({
    "queries": N,
    "features": X.shape[2],
    "mean_eligible_candidates": float(
        eligible.sum(axis=1).mean()
    ),
    "eligible_gold": int(
        (labels.astype(bool) & eligible)
        .any(axis=1).sum()
    )
}, indent=2))

def fit_model(rows):

    mask = eligible[rows]

    x = X[rows][mask]
    y = labels[rows][mask]

    counts = mask.sum(axis=1)

    weights = np.repeat(
        1.0 / counts,
        counts
    )

    weights *= (
        len(weights) / weights.sum()
    )

    assert len(x) == len(y) == len(weights)
    assert len(np.unique(y)) == 2

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.05,
            max_iter=1000,
            solver="lbfgs",
            random_state=42
        )
    )

    model.fit(
        x,
        y,
        logisticregression__sample_weight=weights
    )

    return model

def predict(model, rows):

    value = model.decision_function(
        X[rows].reshape(
            -1, X.shape[2]
        )
    ).reshape(
        len(rows), K
    )

    assert np.isfinite(value).all()

    return value.astype(np.float32)

def metrics(ranks, reference_ranks):

    gain = (
        (reference_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (reference_ranks <= 10)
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

def evaluate_rows(ranked, rows):

    hit = ranked == gold[rows, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

def promote(rows, scores, margin):

    ranked = reference[rows].copy()

    modified = 0
    margins = np.full(
        len(rows),
        np.nan,
        dtype=np.float32
    )

    for i, row in enumerate(rows):

        pos = reference_position[row]

        incumbent_cols = np.flatnonzero(
            (pos >= 6)
            & (pos <= 10)
        )

        challenger_cols = np.flatnonzero(
            (pos > 10)
            & eligible[row]
        )

        if not len(challenger_cols):
            continue

        weakest = incumbent_cols[
            scores[i, incumbent_cols].argmin()
        ]

        strongest = challenger_cols[
            scores[i, challenger_cols].argmax()
        ]

        delta = float(
            scores[i, strongest]
            - scores[i, weakest]
        )

        margins[i] = delta

        if delta <= margin:
            continue

        a = int(pos[weakest]) - 1
        b = int(pos[strongest]) - 1

        ranked[i, a], ranked[i, b] = (
            ranked[i, b],
            ranked[i, a]
        )

        modified += 1

    ranks = evaluate_rows(
        ranked, rows
    )

    return ranked, ranks, modified, margins

thresholds = [
    float("inf"),
    2.0,
    1.5,
    1.0,
    0.75,
    0.5,
    0.25,
    0.0
]

outer = GroupKFold(n_splits=5)

oof_scores = np.full(
    (N, K),
    np.nan,
    dtype=np.float32
)

oof_ranked = reference.copy()
oof_ranks = baseline.copy()

fold_results = []

print("\n===== V169 NESTED GATE SELECTION =====")

for fold, (tr, va) in enumerate(
    outer.split(X, groups=gold),
    1
):

    assert not np.intersect1d(
        gold[tr], gold[va]
    ).size

    inner = GroupKFold(n_splits=3)

    inner_scores = np.full(
        (len(tr), K),
        np.nan,
        dtype=np.float32
    )

    for itr, iva in inner.split(
        X[tr],
        groups=gold[tr]
    ):

        model = fit_model(
            tr[itr]
        )

        inner_scores[iva] = predict(
            model,
            tr[iva]
        )

    assert np.isfinite(
        inner_scores
    ).all()

    selection = []

    for margin in thresholds:

        _, ranks, modified, _ = promote(
            tr,
            inner_scores,
            margin
        )

        result = metrics(
            ranks,
            baseline[tr]
        )

        selection.append((
            result["R@10"],
            -modified,
            margin
        ))

    chosen = max(selection)

    margin = chosen[2]

    model = fit_model(tr)

    scores = predict(
        model, va
    )

    ranked, ranks, modified, _ = promote(
        va,
        scores,
        margin
    )

    oof_scores[va] = scores
    oof_ranked[va] = ranked
    oof_ranks[va] = ranks

    report = {
        "fold": fold,
        "margin": (
            margin
            if np.isfinite(margin)
            else "disabled"
        ),
        "inner_R10": chosen[0],
        "modified": modified,
        **metrics(
            ranks,
            baseline[va]
        )
    }

    fold_results.append(report)

    print(json.dumps(report))

assert np.isfinite(oof_scores).all()

print("\n===== V169 NESTED OOF RESULT =====")

nested_result = metrics(
    oof_ranks,
    baseline
)

print(json.dumps(
    nested_result,
    indent=2
))

all_rows = np.arange(N)

results = []
rank_bank = [
    baseline,
    oof_ranks
]

best_ranks = baseline.copy()
best_ranked = reference.copy()

best_result = {
    "margin": "disabled",
    "modified": 0,
    **metrics(
        baseline,
        baseline
    )
}

print("\n===== V169 EXPLORATORY PROMOTION =====")

for margin in thresholds:

    ranked, ranks, modified, _ = promote(
        all_rows,
        oof_scores,
        margin
    )

    result = {
        "margin": (
            margin
            if np.isfinite(margin)
            else "disabled"
        ),
        "modified": modified,
        **metrics(
            ranks,
            baseline
        )
    }

    results.append(result)
    rank_bank.append(ranks)

    print(json.dumps(result))

    key = (
        result["R@10"],
        -result["modified"]
    )

    best_key = (
        best_result["R@10"],
        -best_result["modified"]
    )

    if key > best_key:

        best_result = result
        best_ranks = ranks.copy()
        best_ranked = ranked.copy()

print("\n===== V169 BEST DEVELOPMENT =====")

print(json.dumps(
    best_result,
    indent=2
))

old_oracle = consensus[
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
    reference_ranked=reference,
    baseline_ranks=baseline,
    oof_scores=oof_scores,
    oof_ranked=oof_ranked,
    oof_ranks=oof_ranks,
    best_ranked=best_ranked,
    best_ranks=best_ranks,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    feature_names=np.asarray(feature_names),
    features=X,
    eligible=eligible
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": metrics(
            baseline, baseline
        ),
        "nested_oof": nested_result,
        "best_development": best_result,
        "folds": fold_results,
        "threshold_results": results,
        "global_oracle": oracle_summary
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Development evaluation only.")
