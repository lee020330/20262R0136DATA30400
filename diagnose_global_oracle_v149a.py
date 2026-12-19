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

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "global_oracle_v149a"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
) as d:
    ids = d["ids"].copy()
    gold = d["gold"].reshape(-1).copy()
    groups = d["global_indices"].reshape(-1).copy()
    mask = d["mask"].astype(bool)
    base_scores = d["combined_scores"].copy()
    raw = d["features"].copy()
    feature_names = [
        str(x) for x in d["feature_names"]
    ]

n, k = ids.shape
MISS = 100000

def ranks_from_scores(scores, candidates, valid):

    order = np.argsort(
        -np.where(
            valid & np.isfinite(scores),
            scores,
            -np.inf
        ),
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        candidates, order, axis=1
    )

    ranked_valid = np.take_along_axis(
        valid & np.isfinite(scores),
        order,
        axis=1
    )

    hit = (
        (ranked == gold[:, None])
        & ranked_valid
    )

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        MISS
    )

base_ranks = ranks_from_scores(
    base_scores, ids, mask
)

with np.load(
    O / "discriminative_prf_v143/results.npz"
) as d:

    assert np.array_equal(gold, d["gold"])
    assert np.array_equal(groups, d["global_indices"])
    assert np.array_equal(ids, d["ids"])

    v142_ranks = d["base_ranks"].copy()

rank_bank = {
    "baseline": base_ranks,
    "V142": v142_ranks
}

sources = [
    (
        "V140",
        "oracle_analysis_v140/ranks.npz",
        100
    ),
    (
        "V141B",
        "adaptive_fusion_v141b/results.npz",
        100
    ),
    (
        "V142",
        "contrastive_rerank_v142/results.npz",
        100
    ),
    (
        "V143",
        "discriminative_prf_v143/results.npz",
        100
    ),
    (
        "V144",
        "prf_ranker_v144/results.npz",
        100
    ),
    (
        "V146",
        "expanded_ranker_v146b/results.npz",
        500
    ),
    (
        "V148",
        "cached_semantic_v148/results.npz",
        500
    )
]

print("===== VERIFIED ORACLE SOURCES =====")

for version, relative, width in sources:

    path = O / relative

    if not path.exists():
        print(version, "MISSING")
        continue

    with np.load(
        path, allow_pickle=True
    ) as d:

        if "gold" not in d.files:
            print(
                version,
                "SKIPPED: gold unavailable"
            )
            continue

        if not np.array_equal(
            gold, d["gold"].reshape(-1)
        ):
            print(
                version,
                "SKIPPED: gold mismatch"
            )
            continue

        verified = False

        if "global_indices" in d.files:

            verified = np.array_equal(
                groups,
                d["global_indices"].reshape(-1)
            )

        elif "ids" in d.files:

            verified = np.array_equal(
                ids, d["ids"]
            )

        if not verified:
            print(
                version,
                "SKIPPED: query mapping unverified"
            )
            continue

        if "oracle_ranks" in d.files:

            ranks = d["oracle_ranks"].reshape(-1)

        elif "all_ranks" in d.files:

            ranks = d["all_ranks"].min(axis=1)

        else:

            print(
                version,
                "SKIPPED: oracle unavailable",
                d.files
            )
            continue

        assert len(ranks) == n

        ranks = np.where(
            ranks <= width,
            ranks,
            MISS
        )

        rank_bank[version + "_oracle"] = ranks

        print(
            version,
            "R10:", round(
                float(np.mean(ranks <= 10)),
                4
            )
        )

def metrics(ranks):

    return {
        f"R@{j}": float(
            np.mean(ranks <= j)
        )
        for j in [1, 5, 10, 20, 30, 50, 100]
    }

print("\n===== CUMULATIVE GLOBAL ORACLE =====")

global_oracle = np.full(
    n, MISS, dtype=np.int64
)

for name, ranks in rank_bank.items():

    previous = global_oracle <= 10

    global_oracle = np.minimum(
        global_oracle, ranks
    )

    gained = (
        ~previous
        & (global_oracle <= 10)
    ).sum()

    print(json.dumps({
        "added_source": name,
        "new_top10_hits": int(gained),
        "cumulative_R10": float(
            np.mean(global_oracle <= 10)
        )
    }))

print("\n===== GLOBAL ORACLE FINAL =====")

print(json.dumps(
    metrics(global_oracle),
    indent=2
))

with np.load(
    O / "cached_semantic_v148/results.npz"
) as d:

    candidates = d["candidates"].copy()
    ce = d["ce"].copy()
    ce_available = d["ce_available"].astype(bool)

    assert np.array_equal(gold, d["gold"])
    assert np.array_equal(groups, d["global_indices"])

ce_ranks = ranks_from_scores(
    ce,
    candidates,
    ce_available
)

candidate_hit = (
    candidates == gold[:, None]
).any(axis=1)

ce_hit = (
    (candidates == gold[:, None])
    & ce_available
).any(axis=1)

failed = global_oracle > 10

print("\n===== GLOBAL FAILURE STATUS =====")

failure_status = {
    "total_failures": int(failed.sum()),
    "gold_ce_rank_1_10": int(
        (failed & (ce_ranks <= 10)).sum()
    ),
    "gold_ce_rank_11_20": int(
        (
            failed
            & (ce_ranks > 10)
            & (ce_ranks <= 20)
        ).sum()
    ),
    "gold_ce_rank_21_50": int(
        (
            failed
            & (ce_ranks > 20)
            & (ce_ranks <= 50)
        ).sum()
    ),
    "gold_ce_rank_51_100": int(
        (
            failed
            & (ce_ranks > 50)
            & (ce_ranks <= 100)
        ).sum()
    ),
    "gold_ce_rank_above100": int(
        (
            failed
            & ce_hit
            & (ce_ranks > 100)
        ).sum()
    ),
    "candidate_without_ce": int(
        (
            failed
            & candidate_hit
            & ~ce_hit
        ).sum()
    ),
    "candidate_missing": int(
        (
            failed
            & ~candidate_hit
        ).sum()
    )
}

print(json.dumps(
    failure_status,
    indent=2
))

print("\n===== CE FAILURE DISTRIBUTION =====")

for label, subset in [
    ("all_queries", np.ones(n, dtype=bool)),
    ("v142_failures", v142_ranks > 10),
    ("global_oracle_failures", failed)
]:

    result = {
        "queries": int(subset.sum())
    }

    for j in [10, 20, 30, 50, 100, 200]:

        result[f"gold_in_ce_top{j}"] = int(
            (subset & (ce_ranks <= j)).sum()
        )

    print(
        label,
        json.dumps(result)
    )

feature_subset = [
    "ce_z",
    "retrieval_z",
    "title_query_coverage",
    "full_query_coverage",
    "feature_query_coverage",
    "description_query_coverage",
    "rare_match_idf",
    "rare_query_coverage",
    "numeric_query_coverage",
    "model_query_coverage",
    "model_no_overlap",
    "title_review_agreement",
    "full_review_agreement"
]

base_order = np.argsort(
    -np.where(mask, base_scores, -np.inf),
    axis=1,
    kind="stable"
)

records = []

for i in np.flatnonzero(failed):

    positions = np.flatnonzero(
        (ids[i] == gold[i]) & mask[i]
    )

    if len(positions) != 1:
        continue

    gp = positions[0]
    competitor = base_order[i, 9]

    record = {
        "global_index": int(groups[i]),
        "gold": int(gold[i]),
        "baseline_rank": int(base_ranks[i]),
        "gold_ce_rank": int(ce_ranks[i]),
        "competitor": int(ids[i, competitor]),
        "feature_differences": {}
    }

    for name in feature_subset:

        if name not in feature_names:
            continue

        j = feature_names.index(name)

        record["feature_differences"][name] = float(
            raw[i, gp, j]
            - raw[i, competitor, j]
        )

    records.append(record)

print("\n===== FAILED GOLD VS BASE RANK10 =====")

for name in feature_subset:

    values = np.asarray([
        row["feature_differences"][name]
        for row in records
        if name in row["feature_differences"]
    ])

    values = values[np.isfinite(values)]

    if len(values) == 0:
        continue

    print(json.dumps({
        "feature": name,
        "cases": len(values),
        "gold_higher_fraction": float(
            np.mean(values > 0)
        ),
        "median_difference": float(
            np.median(values)
        )
    }))

print("\n===== V148 SAVED RESULTS =====")

with open(
    O / "cached_semantic_v148/summary.json",
    encoding="utf-8"
) as f:
    summary = json.load(f)

for key in ["reranking", "promotion"]:

    print("\nSECTION:", key)

    rows = sorted(
        summary.get(key, []),
        key=lambda x: (
            x["R@10"],
            -x.get("loss", 0)
        ),
        reverse=True
    )

    for row in rows[:5]:
        print(json.dumps(row))

print("\nV148 CV SELECTION:")

print(json.dumps(
    summary.get("cv_selection"),
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    gold=gold,
    global_indices=groups,
    global_oracle=global_oracle,
    ce_ranks=ce_ranks,
    failed=failed,
    source_names=np.asarray(list(rank_bank)),
    source_ranks=np.column_stack(
        list(rank_bank.values())
    )
)

with open(
    OUT / "failure_cases.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(records, f, indent=2)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "global_oracle": metrics(global_oracle),
        "failure_status": failure_status
    }, f, indent=2)

print("\nSaved:", OUT)
print("Oracle diagnosis only.")
