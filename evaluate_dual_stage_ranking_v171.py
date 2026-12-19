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

from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "dual_stage_ranking_v171"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

v168 = load(
    O / "model_consensus_v168/results.npz"
)

v170 = load(
    O / "expanded_ce_recovery_v170/results.npz"
)

ids = v168["ids"]
gold = v168["gold"].reshape(-1)
groups = v168["global_indices"].reshape(-1)

assert np.array_equal(
    ids, v170["ids"]
)

assert np.array_equal(
    gold, v170["gold"].reshape(-1)
)

assert np.array_equal(
    groups,
    v170["global_indices"].reshape(-1)
)

reference = v168["best_ranked"]
candidates = v170["candidates"]

N, K = candidates.shape

valid = (
    (candidates >= 0)
    & (candidates < 50000)
)

lookup = []

for i in range(N):

    lookup.append({
        int(pid): j
        for j, pid in enumerate(candidates[i])
        if valid[i, j]
    })

    assert len(lookup[i]) == valid[i].sum()

    assert all(
        int(pid) in lookup[i]
        for pid in reference[i]
    )

old_mask = np.stack([
    np.isin(candidates[i], ids[i])
    & valid[i]
    for i in range(N)
])

new_mask = valid & ~old_mask

labels = (
    candidates == gold[:, None]
) & valid

new_gold = (
    labels & new_mask
).any(axis=1)

reference_full = np.full(
    (N, K), -1, dtype=np.int32
)

reference_positions = np.full(
    (N, K), -1, dtype=np.int32
)

for i in range(N):

    row = reference[i].tolist()

    seen = set(row)

    row.extend([
        int(pid)
        for pid in candidates[i, valid[i]]
        if int(pid) not in seen
    ])

    reference_full[i, :len(row)] = row

    for pos, pid in enumerate(row):

        reference_positions[
            i, lookup[i][pid]
        ] = pos

def ranks_of(ranked):

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

baseline = ranks_of(reference_full)

assert np.isclose(
    (baseline <= 10).mean(), 0.736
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
                1, 5, 10, 20,
                30, 50, 100, 300, 500
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "new_gold_top10": int(
            (
                new_gold
                & (ranks <= 10)
            ).sum()
        )
    }

print("===== V171 BASELINE =====")

print(json.dumps(
    metrics(baseline),
    indent=2
))

def normalize(scores, mask):

    out = np.full(
        scores.shape,
        np.nan,
        dtype=np.float32
    )

    for i in range(N):

        cols = np.flatnonzero(
            mask[i]
        )

        if not len(cols):
            continue

        value = scores[i, cols]

        out[i, cols] = (
            value - value.mean()
        ) / max(
            float(value.std()), 1e-8
        )

    return out

def score_ranks(scores, mask):

    out = np.full(
        scores.shape,
        K + 1,
        dtype=np.int32
    )

    for i in range(N):

        cols = np.flatnonzero(
            mask[i]
        )

        order = cols[
            np.argsort(
                -scores[i, cols],
                kind="stable"
            )
        ]

        out[i, order] = (
            np.arange(len(order)) + 1
        )

    return out

cached_ce = v170["ce_before"]

completed_ce = v170["ce"]

cached_ranker = v170[
    "cached_ce_control_scores"
]

completed_ranker = v170[
    "completed_ce_common_scores"
]

reference_ranker = v170[
    "completed_ce_reference_scores"
]

cached_mask = (
    valid
    & np.isfinite(cached_ce)
    & np.isfinite(cached_ranker)
)

completed_mask = (
    valid
    & np.isfinite(completed_ce)
    & np.isfinite(completed_ranker)
)

shared_mask = (
    cached_mask & completed_mask
)

ranker_consensus = (
    0.5 * normalize(
        cached_ranker,
        shared_mask
    )
    + 0.5 * normalize(
        completed_ranker,
        shared_mask
    )
)

arms = {
    "cached": (
        cached_ce,
        cached_ranker,
        cached_mask
    ),

    "completed": (
        completed_ce,
        completed_ranker,
        completed_mask
    ),

    "shared_consensus": (
        completed_ce,
        ranker_consensus,
        shared_mask
    )
}

print("\n===== V171 SOURCE COVERAGE =====")

for name, (ce, ranker, mask) in arms.items():

    print(json.dumps({
        "source": name,
        "available_pairs": int(mask.sum()),
        "new_available_pairs": int(
            (mask & new_mask).sum()
        ),
        "new_gold_available": int(
            (mask & new_mask & labels).sum()
        )
    }))

prepared = {}

for name, (ce, ranker, mask) in arms.items():

    prepared[name] = {
        "ce_z": normalize(ce, mask),
        "ranker_z": normalize(ranker, mask),
        "ce_rank": score_ranks(ce, mask),
        "ranker_rank": score_ranks(ranker, mask),
        "mask": mask
    }

def promote(
    source,
    ce_weight,
    top_limit,
    margin,
    agreement_margin
):

    data = prepared[source]

    ce_z = data["ce_z"]
    ranker_z = data["ranker_z"]

    combined = (
        ce_weight * ce_z
        + (1.0 - ce_weight) * ranker_z
    )

    ranked = reference_full.copy()

    modified = np.zeros(
        N, dtype=bool
    )

    for i in range(N):

        incumbent_cols = np.asarray([
            lookup[i][int(pid)]
            for pid in reference[i, 5:10]
        ])

        incumbent_cols = incumbent_cols[
            data["mask"][i, incumbent_cols]
        ]

        if not len(incumbent_cols):
            continue

        challenger_cols = np.flatnonzero(
            new_mask[i]
            & data["mask"][i]
            & (data["ce_rank"][i] <= top_limit)
            & (data["ranker_rank"][i] <= top_limit)
        )

        if not len(challenger_cols):
            continue

        weakest = incumbent_cols[
            combined[i, incumbent_cols].argmin()
        ]

        eligible = []

        for col in challenger_cols:

            ce_delta = (
                ce_z[i, col]
                - ce_z[i, weakest]
            )

            ranker_delta = (
                ranker_z[i, col]
                - ranker_z[i, weakest]
            )

            total_delta = (
                combined[i, col]
                - combined[i, weakest]
            )

            if (
                ce_delta >= agreement_margin
                and ranker_delta >= agreement_margin
                and total_delta > margin
            ):

                eligible.append(col)

        if not eligible:
            continue

        eligible = np.asarray(
            eligible, dtype=np.int32
        )

        strongest = eligible[
            combined[i, eligible].argmax()
        ]

        a = reference_positions[i, weakest]
        b = reference_positions[i, strongest]

        assert 5 <= a < 10
        assert b >= 100

        ranked[i, a], ranked[i, b] = (
            ranked[i, b],
            ranked[i, a]
        )

        modified[i] = True

    ranks = ranks_of(ranked)

    return ranked, ranks, modified

results = []
configs = []

rank_bank = [baseline]

best_ranks = baseline.copy()
best_ranked = reference_full.copy()

best_result = {
    "source": "baseline",
    "modified": 0,
    **metrics(baseline)
}

print("\n===== V171 CONFIG SEARCH =====")

for source in prepared:

    for ce_weight in [0.25, 0.5, 0.75]:

        for top_limit in [20, 40, 80]:

            for margin in [0.0, 0.5, 1.0]:

                for agreement_margin in [-0.5, 0.0]:

                    cfg = {
                        "source": source,
                        "ce_weight": ce_weight,
                        "top_limit": top_limit,
                        "margin": margin,
                        "agreement_margin": agreement_margin
                    }

                    ranked, ranks, modified = promote(
                        **cfg
                    )

                    result = {
                        **cfg,
                        "modified": int(modified.sum()),
                        **metrics(ranks)
                    }

                    configs.append(cfg)
                    results.append(result)
                    rank_bank.append(ranks)

                    key = (
                        result["R@10"],
                        -result["modified"],
                        result["R@20"]
                    )

                    best_key = (
                        best_result["R@10"],
                        -best_result["modified"],
                        best_result["R@20"]
                    )

                    if key > best_key:

                        best_result = result.copy()
                        best_ranks = ranks.copy()
                        best_ranked = ranked.copy()

print("\n===== V171 TOP CONFIGURATIONS =====")

for result in sorted(
    results,
    key=lambda x: (
        x["R@10"],
        -x["modified"],
        x["R@20"]
    ),
    reverse=True
)[:15]:

    print(json.dumps(result))

all_ranks = np.stack(rank_bank)

cv_ranks = baseline.copy()

cv_ranked = reference_full.copy()

fold_reports = []

splitter = GroupKFold(
    n_splits=5
)

print("\n===== V171 CV SELECTION =====")

for fold, (tr, va) in enumerate(
    splitter.split(
        candidates,
        groups=gold
    ),
    1
):

    train_r10 = (
        all_ranks[:, tr] <= 10
    ).mean(axis=1)

    train_r20 = (
        all_ranks[:, tr] <= 20
    ).mean(axis=1)

    selected = max(
        range(len(all_ranks)),
        key=lambda j: (
            train_r10[j],
            train_r20[j],
            -j
        )
    )

    if selected == 0:

        cfg = {
            "source": "baseline"
        }

    else:

        cfg = configs[
            selected - 1
        ]

        ranked, ranks, modified = promote(
            **cfg
        )

        cv_ranked[va] = ranked[va]

    cv_ranks[va] = all_ranks[
        selected, va
    ]

    fold_report = {
        "fold": fold,
        "config": cfg,
        "validation_R10": float(
            (cv_ranks[va] <= 10).mean()
        )
    }

    fold_reports.append(fold_report)

    print(json.dumps(fold_report))

print("\n===== V171 BEST DEVELOPMENT =====")

print(json.dumps(
    best_result,
    indent=2
))

print("\n===== V171 CV RESULT =====")

cv_result = metrics(cv_ranks)

print(json.dumps(
    cv_result,
    indent=2
))

old_oracle = v170[
    "global_oracle"
]

oracle = all_ranks.min(axis=0)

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
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    reference_ranked=reference_full,
    baseline_ranks=baseline,
    best_ranked=best_ranked,
    best_ranks=best_ranks,
    cv_ranked=cv_ranked,
    cv_ranks=cv_ranks,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    all_ranks=all_ranks,
    configs_json=np.asarray(
        json.dumps(configs)
    )
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": metrics(baseline),
        "best_development": best_result,
        "cv_result": cv_result,
        "folds": fold_reports,
        "global_oracle": oracle_summary,
        "results": results,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("New model training: No")
print("Exploratory development evaluation only.")
