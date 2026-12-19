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
OUT = O / "existing_model_complementarity_v156"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {key: d[key] for key in d.files}

d = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v143 = load(
    O / "discriminative_prf_v143/results.npz"
)

ids = d["ids"]
gold = d["gold"].reshape(-1)
groups = d["global_indices"]
mask = d["mask"].astype(bool)

n, k = ids.shape

assert mask.all()

for key in ["ids", "gold", "global_indices"]:
    assert np.array_equal(d[key], v143[key])

reference_order = v143["base_order"]

reference_ids = np.take_along_axis(
    ids, reference_order, axis=1
)

def ranks_of(ranked):
    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

reference = ranks_of(reference_ids)

assert np.isclose(
    (reference <= 10).mean(),
    0.719
)

def evaluate(ranks):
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
            f"R@{j}": float(
                (ranks <= j).mean()
            )
            for j in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def zscore(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

score_bank = {}

for name in [
    "ce",
    "retrieval",
    "combined_scores",
    "evidence_only_scores"
]:

    if name in d:

        x = d[name]

        assert x.shape == ids.shape
        assert np.isfinite(x).all()

        score_bank[name] = x.copy()

TOP = 50

top_ids = reference_ids[:, :TOP]

sources = {
    "V154_initial":
        "residual_late_interaction_v154/holdout_initial.npz",

    "V154_trained":
        "residual_late_interaction_v154/holdout_trained.npz",

    "V155_initial":
        "boundary_late_interaction_v155/holdout_initial.npz",

    "V155_trained":
        "boundary_late_interaction_v155/holdout_trained.npz"
}

semantic_bank = {}

for name, relative in sources.items():

    s = load(O / relative)

    assert np.array_equal(
        s["global_indices"], groups
    )

    assert np.array_equal(
        s["gold"], gold
    )

    assert np.array_equal(
        s["candidates"], top_ids
    )

    assert s["scores"].shape == top_ids.shape
    assert np.isfinite(s["scores"]).all()

    semantic_bank[name] = s["scores"]

print("===== V156 BASELINE =====")
print(json.dumps(evaluate(reference)))

rank_bank = {
    "V142_reference": reference
}

print("\n===== EXISTING MODEL PERFORMANCE =====")

for name, score in score_bank.items():

    order = np.argsort(
        -score,
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    ranks = ranks_of(ranked)

    rank_bank[name] = ranks

    print(json.dumps({
        "model": name,
        **evaluate(ranks)
    }))

print("\n===== SEMANTIC ONLY PERFORMANCE =====")

for name, score in semantic_bank.items():

    order = np.argsort(
        -score,
        axis=1,
        kind="stable"
    )

    ranked = np.concatenate([
        np.take_along_axis(
            top_ids, order, axis=1
        ),
        reference_ids[:, TOP:]
    ], axis=1)

    ranks = ranks_of(ranked)

    rank_bank[name] = ranks

    print(json.dumps({
        "model": name,
        **evaluate(ranks),
        "failed_gold_recovered": int(
            (
                (reference > 10)
                & (ranks <= 10)
            ).sum()
        )
    }))

print("\n===== TRAINED SCORE CORRELATION =====")

a = semantic_bank["V154_trained"]
b = semantic_bank["V155_trained"]

az = zscore(a)
bz = zscore(b)

correlation = (az * bz).mean(axis=1)

print(json.dumps({
    "mean_correlation": float(
        correlation.mean()
    ),
    "median_correlation": float(
        np.median(correlation)
    )
}, indent=2))

aligned = {
    name: np.take_along_axis(
        score,
        reference_order[:, :TOP],
        axis=1
    )
    for name, score in score_bank.items()
}

semantic_bank["trained_mean"] = (
    zscore(semantic_bank["V154_trained"])
    + zscore(semantic_bank["V155_trained"])
) / 2

position = np.broadcast_to(
    -np.log1p(
        np.arange(TOP, dtype=np.float32)
    )[None, :],
    (n, TOP)
)

position = zscore(position)

def protected_rank(score, protect):

    tail = np.argsort(
        -score[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (n, protect)
    )

    order = np.concatenate([
        prefix, tail
    ], axis=1)

    ranked = np.concatenate([
        np.take_along_axis(
            top_ids, order, axis=1
        ),
        reference_ids[:, TOP:]
    ], axis=1)

    return ranks_of(ranked)

print("\n===== MATCHED FUSION COMPARISON =====")

results = []

for semantic_name in [
    "V154_initial",
    "V154_trained",
    "V155_trained",
    "trained_mean"
]:

    semantic = zscore(
        semantic_bank[semantic_name]
    )

    for semantic_weight in [
        0.1, 0.25, 0.5
    ]:

        for ce_weight in [
            0.0, 0.15, 0.3
        ]:

            for retrieval_weight in [
                0.0, 0.15, 0.3
            ]:

                score = (
                    position
                    + semantic_weight * semantic
                    + ce_weight * zscore(
                        aligned["ce"]
                    )
                    + retrieval_weight * zscore(
                        aligned["retrieval"]
                    )
                )

                ranks = protected_rank(
                    score,
                    protect=5
                )

                name = (
                    f"{semantic_name}_"
                    f"{semantic_weight}_"
                    f"{ce_weight}_"
                    f"{retrieval_weight}"
                )

                rank_bank[name] = ranks

                result = {
                    "name": name,
                    "semantic": semantic_name,
                    "semantic_weight":
                        semantic_weight,
                    "ce_weight": ce_weight,
                    "retrieval_weight":
                        retrieval_weight,
                    **evaluate(ranks)
                }

                results.append(result)

results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

for row in results[:10]:
    print(json.dumps(row))

print("\n===== BEST RESULT PER SEMANTIC MODEL =====")

for name in [
    "V154_initial",
    "V154_trained",
    "V155_trained",
    "trained_mean"
]:

    best = next(
        row for row in results
        if row["semantic"] == name
    )

    print(json.dumps(best))

previous = load(
    O / "boundary_late_interaction_v155/results.npz"
)

assert np.array_equal(
    previous["gold"], gold
)

assert np.array_equal(
    previous["global_indices"], groups
)

old_oracle = previous["global_oracle"]

new_oracle = np.minimum(
    old_oracle,
    np.min(
        np.stack(
            list(rank_bank.values())
        ),
        axis=0
    )
)

print("\n===== UPDATED GLOBAL ORACLE =====")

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

print(json.dumps(
    oracle_summary, indent=2
))

print("\n===== REMAINING CE ERRORS =====")

ce_ranks = rank_bank["ce"]

failure = new_oracle > 10

for j in [10, 20, 30, 50, 100]:

    print(json.dumps({
        "ce_top": j,
        "remaining_failed_gold": int(
            (failure & (ce_ranks <= j)).sum()
        )
    }))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    reference_ranks=reference,
    global_oracle=new_oracle,
    source_names=np.asarray(
        list(rank_bank)
    ),
    source_ranks=np.column_stack(
        list(rank_bank.values())
    )
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(reference),
        "results": results,
        "global_oracle": oracle_summary
    }, f, indent=2)

print("\nSaved:", OUT)
print("CPU development diagnosis only.")
