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

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "model_consensus_v168"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

base = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

ids = base["ids"]
gold = base["gold"].reshape(-1)
groups = base["global_indices"].reshape(-1)

N, K = ids.shape

assert base["mask"].all()
assert K == 100

lookup = [
    {int(p): j for j, p in enumerate(row)}
    for row in ids
]

def verify(d):
    assert np.array_equal(
        d["gold"].reshape(-1), gold
    )
    assert np.array_equal(
        d["global_indices"].reshape(-1), groups
    )

def zscore(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True) + 1e-8
    )

def ranks_from_scores(scores):
    order = np.argsort(
        -scores, axis=1, kind="stable"
    )
    return (
        np.argsort(order, axis=1, kind="stable") + 1
    ).astype(np.float32)

def gold_ranks(ranked):
    hit = ranked == gold[:, None]
    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

def order_from_scores(scores):
    order = np.argsort(
        -scores, axis=1, kind="stable"
    )
    return np.take_along_axis(ids, order, axis=1)

def aligned(values, source_ids):
    result = np.full(
        (N, K), np.nan, dtype=np.float32
    )

    for i in range(N):
        for j, pid in enumerate(source_ids[i]):
            col = lookup[i].get(int(pid))

            if col is not None:
                result[i, col] = values[i, j]

    return result

base_scores = base["combined_scores"]
base_ranked = order_from_scores(base_scores)
baseline = gold_ranks(base_ranked)

assert np.isclose(
    (baseline <= 10).mean(), 0.700
)

bank = {}
families = {}

def add(name, family, ranks):
    assert ranks.shape == (N, K)
    assert np.isfinite(ranks).all()

    bank[name] = ranks.astype(np.float32)
    families.setdefault(family, []).append(name)

def add_scores(name, family, scores):
    add(
        name, family,
        ranks_from_scores(scores)
    )

def add_ranked(name, family, ranked):
    result = np.full(
        (N, K), np.nan, dtype=np.float32
    )

    for i in range(N):

        seen = set()
        ordered = []

        for pid in ranked[i]:

            p = int(pid)

            if p in lookup[i] and p not in seen:
                ordered.append(p)
                seen.add(p)

        for pid in base_ranked[i]:

            p = int(pid)

            if p not in seen:
                ordered.append(p)
                seen.add(p)

        assert len(ordered) == K

        for j, p in enumerate(ordered):
            result[i, lookup[i][p]] = j + 1

    add(name, family, result)

def add_partial(name, family, scores, source_ids):

    ranked = []

    for i in range(N):

        order = np.argsort(
            -scores[i], kind="stable"
        )

        ranked.append(source_ids[i, order])

    add_ranked(
        name, family, np.asarray(ranked)
    )

add_scores("combined", "base", base_scores)
add_scores("ce", "ce", base["ce"])
add_scores("retrieval", "retrieval", base["retrieval"])

if "evidence_only_scores" in base:

    add_scores(
        "evidence",
        "retrieval",
        base["evidence_only_scores"]
    )

v143 = load(
    O / "discriminative_prf_v143/results.npz"
)

verify(v143)

assert np.array_equal(v143["ids"], ids)

v142_order = v143["base_order"]

assert v142_order.shape == ids.shape

v142_ranked = np.take_along_axis(
    ids, v142_order, axis=1
)

assert np.isclose(
    (gold_ranks(v142_ranked) <= 10).mean(),
    0.719
)

add_ranked(
    "v142", "ranker", v142_ranked
)

v142_top = v142_ranked[:, :50]

def align_top(scores, source_ids, target_ids):

    result = np.empty(
        target_ids.shape,
        dtype=np.float32
    )

    for i in range(N):

        index = {
            int(p): j
            for j, p in enumerate(source_ids[i])
        }

        for j, pid in enumerate(target_ids[i]):

            result[i, j] = scores[
                i, index[int(pid)]
            ]

    assert np.isfinite(result).all()

    return result

v154 = load(
    O / "residual_late_interaction_v154/holdout_trained.npz"
)

v155 = load(
    O / "boundary_late_interaction_v155/holdout_trained.npz"
)

verify(v154)
verify(v155)

s154 = align_top(
    v154["scores"],
    v154["candidates"],
    v142_top
)

s155 = align_top(
    v155["scores"],
    v155["candidates"],
    v142_top
)

semantic_mean = zscore(
    0.5 * zscore(s154)
    + 0.5 * zscore(s155)
)

ce_top = align_top(
    base["ce"], ids, v142_top
)

retrieval_top = align_top(
    base["retrieval"], ids, v142_top
)

position = np.broadcast_to(
    -np.log1p(np.arange(50))[None, :],
    v142_top.shape
)

v156_scores = (
    zscore(position)
    + 0.5 * semantic_mean
    + 0.3 * zscore(ce_top)
    + 0.3 * zscore(retrieval_top)
)

v156_scores[:, :5] = (
    1e6 - np.arange(5)
)

v156_order = np.argsort(
    -v156_scores, axis=1, kind="stable"
)

v156_ranked = np.concatenate([
    np.take_along_axis(
        v142_top, v156_order, axis=1
    ),
    v142_ranked[:, 50:]
], axis=1)

v156_ranks = gold_ranks(v156_ranked)

print("===== V156 REPRODUCTION =====")
print("R@10:", float(
    (v156_ranks <= 10).mean()
))

add_ranked(
    "v156", "late_interaction", v156_ranked
)

add_partial(
    "v154", "late_interaction",
    s154, v142_top
)

add_partial(
    "v155", "late_interaction",
    s155, v142_top
)

sources = [
    (
        "list_aware_reranker_v162",
        "semantic",
        "semantic",
        "semantic"
    ),
    (
        "list_aware_reranker_v162",
        "list_aware",
        "list_aware",
        "semantic"
    ),
    (
        "multiview_dense_v163",
        "multi_view",
        "multiview",
        "dense"
    ),
    (
        "attribute_bm25_v164",
        "lexical",
        "lexical",
        "lexical"
    ),
    (
        "attribute_bm25_v164",
        "semantic_dense",
        "semantic_dense",
        "hybrid"
    ),
    (
        "attribute_bm25_v164",
        "semantic_dense_lexical",
        "semantic_dense_lexical",
        "hybrid"
    ),
    (
        "residual_dense_v165",
        "multiview_initial",
        "dense_initial",
        "dense"
    ),
    (
        "residual_dense_v165",
        "multiview_trained",
        "dense_trained",
        "dense"
    ),
    (
        "residual_dense_v165",
        "full_trained",
        "dense_full_trained",
        "dense"
    ),
    (
        "expanded_multiview_v167",
        "expanded_core",
        "expanded_core",
        "expanded"
    ),
    (
        "expanded_multiview_v167",
        "expanded_multiview",
        "expanded_multiview",
        "expanded"
    )
]

for folder, key, name, family in sources:

    path = O / folder / "results.npz"

    if not path.exists():
        print("Missing:", path)
        continue

    d = load(path)
    verify(d)

    score_key = f"{key}_scores"

    if score_key not in d:
        print("Missing score:", score_key)
        continue

    source_ids = d["candidates"]
    score = d[score_key]

    assert source_ids.shape == score.shape

    add_partial(
        name,
        family,
        score,
        source_ids
    )

    rank_key = f"{key}_ranked"

    if rank_key in d:

        add_ranked(
            name + "_fused",
            family,
            d[rank_key]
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
            for k in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(gain.sum() - loss.sum())
    }

print("\n===== V168 SOURCE STATUS =====")

for name, ranks in bank.items():

    ranked = order_from_scores(-ranks)

    print(json.dumps({
        "source": name,
        **metrics(
            gold_ranks(ranked),
            v156_ranks
        )
    }))

print("\n===== MODEL FAMILIES =====")

for family, names in families.items():
    print(family, names)

family_names = list(families)

def family_scores(mode, rrf_k=20):

    result = {}

    for family, names in families.items():

        values = []

        for name in names:

            r = bank[name]

            if mode == "rrf":

                s = 1.0 / (rrf_k + r)

            elif mode == "logrank":

                s = -np.log(r)

            elif mode == "borda":

                s = -r

            else:
                raise ValueError(mode)

            values.append(zscore(s))

        result[family] = zscore(
            np.mean(values, axis=0)
        )

    return result

reference_ranks = ranks_from_scores(
    aligned(
        -np.broadcast_to(
            np.arange(1, K + 1)[None, :],
            v156_ranked.shape
        ),
        v156_ranked
    )
)

reference_score = zscore(
    -np.log(reference_ranks)
)

reference = v156_ranks

def consensus_rank(scores, protect):

    s = scores.copy()

    if protect:

        for i in range(N):

            for j, pid in enumerate(
                v156_ranked[i, :protect]
            ):

                s[i, lookup[i][int(pid)]] = (
                    1e6 - j
                )

    ranked = order_from_scores(s)

    return gold_ranks(ranked), ranked

results = []
configs = []
rank_bank = []
ranked_bank = []

family_sets = {
    "all": family_names,

    "without_expanded": [
        f for f in family_names
        if f != "expanded"
    ],

    "semantic_hybrid": [
        f for f in [
            "semantic",
            "dense",
            "hybrid",
            "late_interaction",
            "lexical"
        ]
        if f in families
    ],

    "strong": [
        f for f in [
            "base",
            "ranker",
            "late_interaction",
            "hybrid"
        ]
        if f in families
    ]
}

print("\n===== V168 CONSENSUS SEARCH =====")

for mode, rrf_k in [
    ("rrf", 10),
    ("rrf", 30),
    ("rrf", 60),
    ("logrank", 0),
    ("borda", 0)
]:

    fs = family_scores(mode, rrf_k)

    for group_name, selected in family_sets.items():

        if not selected:
            continue

        consensus = zscore(
            np.mean([
                fs[f] for f in selected
            ], axis=0)
        )

        for alpha in [0.15, 0.30, 0.50, 0.75, 1.0]:

            score = (
                (1.0 - alpha) * reference_score
                + alpha * consensus
            )

            for protect in [0, 3, 5, 7]:

                ranks, ranked = consensus_rank(
                    score, protect
                )

                cfg = {
                    "mode": mode,
                    "rrf_k": rrf_k,
                    "families": group_name,
                    "alpha": alpha,
                    "protect": protect
                }

                result = {
                    **cfg,
                    **metrics(ranks, reference)
                }

                configs.append(cfg)
                results.append(result)

                rank_bank.append(ranks)
                ranked_bank.append(ranked)

rank_bank = np.stack(rank_bank)

best_idx = max(
    range(len(results)),
    key=lambda i: (
        results[i]["R@10"],
        results[i]["R@20"],
        results[i]["R@5"]
    )
)

best_ranks = rank_bank[best_idx]
best_ranked = ranked_bank[best_idx]

print("\n===== V168 TOP CONFIGURATIONS =====")

for result in sorted(
    results,
    key=lambda r: (
        r["R@10"], r["R@20"], r["R@5"]
    ),
    reverse=True
)[:15]:

    print(json.dumps(result))

all_ranks = np.concatenate([
    reference[None, :],
    rank_bank
], axis=0)

cv_ranks = reference.copy()
cv_ranked = v156_ranked.copy()

splitter = GroupKFold(n_splits=5)

print("\n===== V168 CV CONFIG SELECTION =====")

for fold, (tr, va) in enumerate(
    splitter.split(ids, groups=gold),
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

    cv_ranks[va] = all_ranks[
        selected, va
    ]

    if selected == 0:

        cfg = {"mode": "baseline"}

    else:

        cfg = configs[selected - 1]
        cv_ranked[va] = ranked_bank[
            selected - 1
        ][va]

    print(json.dumps({
        "fold": fold,
        "config": cfg,
        "validation_R10": float(
            (cv_ranks[va] <= 10).mean()
        )
    }))

print("\n===== V168 BEST DEVELOPMENT =====")

print(json.dumps(
    results[best_idx],
    indent=2
))

print("\n===== V168 CV SELECTION RESULT =====")

print(json.dumps(
    metrics(cv_ranks, reference),
    indent=2
))

previous = load(
    O / "expanded_multiview_v167/results.npz"
)

verify(previous)

assert np.array_equal(
    previous["ids"], ids
)

old_oracle = previous["global_oracle"]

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
    oracle_summary, indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    reference_ranks=reference,
    reference_ranked=v156_ranked,
    best_ranks=best_ranks,
    best_ranked=best_ranked,
    cv_ranks=cv_ranks,
    cv_ranked=cv_ranked,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    source_names=np.asarray(list(bank)),
    source_candidate_ranks=np.stack(
        list(bank.values()), axis=2
    ),
    configs_json=np.asarray(
        json.dumps(configs)
    ),
    all_ranks=all_ranks
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "reference": metrics(
            reference, reference
        ),
        "best": results[best_idx],
        "cv_selection": metrics(
            cv_ranks, reference
        ),
        "global_oracle": oracle_summary,
        "results": results
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Exploratory development evaluation only.")
