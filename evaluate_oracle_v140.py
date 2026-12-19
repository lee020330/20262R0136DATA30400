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
SOURCE = ROOT / "outputs/independent_evidence_v121e2/fixed_holdout.npz"
OUT = ROOT / "outputs/oracle_analysis_v140"
OUT.mkdir(parents=True, exist_ok=True)

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

data = np.load(SOURCE, allow_pickle=True)

ids = data["ids"]
gold = data["gold"].reshape(-1)
mask = data["mask"].astype(bool)

n, k = ids.shape
assert len(gold) == n

print("===== DATA STATUS =====")
print("Queries:", n)
print("Candidates:", k)
print("Keys:", data.files)

def ranks_from_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == ids.shape
    scores = np.where(mask & np.isfinite(scores), scores, -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked_ids = np.take_along_axis(ids, order, axis=1)
    ranked_mask = np.take_along_axis(mask, order, axis=1)
    hits = (ranked_ids == gold[:, None]) & ranked_mask
    return np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, k + 1)

score_keys = [
    "ce",
    "retrieval",
    "combined_scores",
    "evidence_only_scores"
]

ranks = {}

for name in score_keys:
    if name in data.files and data[name].shape == ids.shape:
        ranks[name] = ranks_from_scores(data[name])

for name in [
    "combined_ranker_predictions",
    "evidence_only_fusion_predictions"
]:
    if name not in data.files:
        continue

    pred = np.asarray(data[name])

    if pred.ndim != 2 or pred.shape[0] != n:
        continue

    if not np.isin(pred, ids).all():
        print("Skipped prediction format:", name)
        continue

    valid = ((pred[:, :, None] == ids[:, None, :]) &
             mask[:, None, :]).any(axis=2)

    hits = (pred == gold[:, None]) & valid

    ranks[name] = np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        k + 1
    )

if not ranks:
    raise RuntimeError("No usable ranking arrays found.")

ks = [1, 5, 10, 20, 30, 50, 100]
ks = [x for x in ks if x <= k]

results = {}

print("\n===== MODEL RECALL =====")

for name, r in ranks.items():
    results[name] = {
        f"R@{x}": float(np.mean(r <= x))
        for x in ks
    }
    print(name, json.dumps(results[name]))

oracle = np.min(np.stack(list(ranks.values())), axis=0)

results["oracle"] = {
    f"R@{x}": float(np.mean(oracle <= x))
    for x in ks
}

candidate_hit = ((ids == gold[:, None]) & mask).any(axis=1)

results["candidate_recall"] = float(candidate_hit.mean())

print("\n===== ORACLE RECALL =====")
print(json.dumps(results["oracle"], indent=2))

base_name = max(ranks, key=lambda name: np.mean(ranks[name] <= 10))
base = ranks[base_name]

print("\n===== BEST BASELINE =====")
print(base_name)

print("\n===== FAILURE DISTRIBUTION =====")

for low, high in [(1, 10), (11, 20), (21, 30),
                  (31, 50), (51, k)]:
    if low <= high:
        count = int(((base >= low) & (base <= high)).sum())
        print(f"Rank {low}-{high}: {count}")

print("Candidate missing:", int((~candidate_hit).sum()))

print("\n===== COMPLEMENTARITY =====")

for name, r in ranks.items():
    gain = int(((base > 10) & (r <= 10)).sum())
    loss = int(((base <= 10) & (r > 10)).sum())
    print(name, "gain:", gain, "loss:", loss)

recoverable = (base > 10) & (oracle <= 10)

print("Oracle recoverable:", int(recoverable.sum()))

np.savez_compressed(
    OUT / "ranks.npz",
    base_ranks=base,
    oracle_ranks=oracle,
    recoverable=recoverable,
    candidate_hit=candidate_hit,
    **{f"rank_{name}": r for name, r in ranks.items()}
)

with open(OUT / "summary.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved:", OUT)
