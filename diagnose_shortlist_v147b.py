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
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/shortlist_diagnosis_v147b"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(
    ROOT / "outputs/expanded_ranker_v146b/results.npz"
) as d:

    candidates = d["candidates"]
    gold = d["gold"].reshape(-1)
    groups = d["global_indices"]
    base_ranks = d["base_ranks"]

    scores = {
        key: d[key]
        for key in d.files
        if key.startswith("oof_")
    }

n, width = candidates.shape
OLD = 100

assert width == 500
assert len(gold) == n

old_hit = (
    candidates[:, :OLD] == gold[:, None]
).any(axis=1)

expanded_hit = (
    candidates == gold[:, None]
).any(axis=1)

recovered = (~old_hit) & expanded_hit

print("===== SHORTLIST DATA =====")
print("Queries:", n)
print("Original missing:", int((~old_hit).sum()))
print("Recovered missing:", int(recovered.sum()))
print("Still missing:", int((~expanded_hit).sum()))

budgets = [5, 10, 20, 30, 50, 75, 100, 200]

rankings = {
    "anchored_prf_order": candidates[:, OLD:]
}

for name, score in scores.items():

    assert score.shape[0] == n

    candidate_subset = candidates[
        :, OLD:score.shape[1]
    ]

    order = np.argsort(
        -score[:, OLD:],
        axis=1,
        kind="stable"
    )

    rankings[name] = np.take_along_axis(
        candidate_subset,
        order,
        axis=1
    )

results = []

print("\n===== NEW CANDIDATE SHORTLIST =====")

for name, ranked in rankings.items():

    for budget in budgets:

        if budget > ranked.shape[1]:
            continue

        selected = ranked[:, :budget]

        hit = (
            selected == gold[:, None]
        ).any(axis=1)

        recovered_count = int(
            (hit & recovered).sum()
        )

        result = {
            "method": name,
            "budget": budget,
            "total_pairs": n * budget,
            "recovered_gold": recovered_count,
            "recovered_fraction": float(
                recovered_count
                / max(int(recovered.sum()), 1)
            ),
            "preserved_candidate_recall": float(
                (old_hit | hit).mean()
            )
        }

        results.append(result)
        print(json.dumps(result))

print("\n===== BEST METHOD PER BUDGET =====")

for budget in budgets:

    valid = [
        row for row in results
        if row["budget"] == budget
    ]

    if valid:

        best = max(
            valid,
            key=lambda x: x["recovered_gold"]
        )

        print(json.dumps(best))

print("\n===== BUDGET ORACLE =====")

for budget in budgets:

    union_hit = np.zeros(n, dtype=bool)

    available = [
        ranked for ranked in rankings.values()
        if ranked.shape[1] >= budget
    ]

    for ranked in available:

        union_hit |= (
            ranked[:, :budget] == gold[:, None]
        ).any(axis=1)

    print(json.dumps({
        "budget_per_method": budget,
        "number_of_methods": len(available),
        "oracle_recovered_gold": int(
            (union_hit & recovered).sum()
        ),
        "candidate_recall": float(
            (old_hit | union_hit).mean()
        )
    }))

np.savez_compressed(
    OUT / "shortlists.npz",
    gold=gold,
    global_indices=groups,
    candidates=candidates,
    **rankings
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(results, f, indent=2)

print("\nSaved:", OUT)
print("Shortlist diagnosis only.")
