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
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/independent_evidence_v121e2/fixed_holdout.npz"
OUT = ROOT / "outputs/adaptive_fusion_v141b"
OUT.mkdir(parents=True, exist_ok=True)

d = np.load(SOURCE, allow_pickle=True)

ids = d["ids"]
gold = d["gold"].reshape(-1)
mask = d["mask"].astype(bool)

n, k = ids.shape

names = [
    "combined_scores",
    "retrieval",
    "ce",
    "evidence_only_scores"
]

def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    valid = mask & np.isfinite(x)

    count = np.maximum(valid.sum(axis=1, keepdims=True), 1)

    mu = np.where(valid, x, 0).sum(
        axis=1, keepdims=True
    ) / count

    centered = np.where(valid, x - mu, 0)

    sd = np.sqrt(
        (centered ** 2).sum(
            axis=1, keepdims=True
        ) / count
    )

    return np.where(
        valid,
        centered / (sd + 1e-8),
        -20.0
    )

scores = np.stack([
    normalize(d[name])
    for name in names
], axis=1)

def get_order(x):
    return np.argsort(
        -np.where(mask, x, -np.inf),
        axis=1,
        kind="stable"
    )

def get_rank(x):
    order = get_order(x)

    ranked_ids = np.take_along_axis(
        ids, order, axis=1
    )

    ranked_mask = np.take_along_axis(
        mask, order, axis=1
    )

    hit = (
        (ranked_ids == gold[:, None])
        & ranked_mask
    )

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        k + 1
    )

def metrics(r):
    return {
        f"R@{j}": float(np.mean(r <= j))
        for j in [1, 5, 10, 20, 30, 50, 100]
        if j <= k
    }

features = []
orders = []

for m in range(len(names)):
    x = scores[:, m]
    order = get_order(x)
    orders.append(order)

    s = np.take_along_axis(
        x, order, axis=1
    )

    features.extend([
        s[:, 0],
        s[:, 0] - s[:, 1],
        s[:, 0] - s[:, 4],
        s[:, 0] - s[:, 9],
        s[:, 9] - s[:, 10],
        s[:, 9] - s[:, 19],
        s[:, :10].mean(axis=1),
        s[:, :10].std(axis=1),
        s[:, 10:50].mean(axis=1)
    ])

for a in range(len(names)):
    for b in range(a + 1, len(names)):
        for topk in [5, 10, 20, 50]:
            overlap = np.array([
                len(set(x[:topk]) & set(y[:topk]))
                / topk
                for x, y in zip(
                    orders[a], orders[b]
                )
            ])

            features.append(overlap)

        features.append(
            np.mean(
                np.where(
                    mask,
                    scores[:, a] * scores[:, b],
                    0
                ),
                axis=1
            )
        )

X = np.column_stack(features)

arms = []

for ret in [0, 0.25, 0.5, 1.0]:
    for ce in [0, 0.25, 0.5]:
        for ev in [0, 0.25, 0.5, 1.0]:
            arms.append([1.0, ret, ce, ev])

arms = np.asarray(arms)

all_ranks = []

for weights in arms:
    fused = np.einsum(
        "nmk,m->nk",
        scores,
        weights
    )

    all_ranks.append(get_rank(fused))

all_ranks = np.column_stack(all_ranks)

utility = (
    (all_ranks <= 10).astype(float)
    + 0.03 / np.log2(all_ranks + 1)
)

base_ranks = get_rank(d["combined_scores"])

base_utility = (
    (base_ranks <= 10).astype(float)
    + 0.03 / np.log2(base_ranks + 1)
)

delta = utility - base_utility[:, None]

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

adaptive_ranks = base_ranks.copy()
static_ranks = base_ranks.copy()

adaptive_scores = np.asarray(
    d["combined_scores"],
    dtype=np.float64
).copy()

chosen_arms = np.zeros(n, dtype=int)
predicted_gain = np.zeros(n)

for fold, (tr, va) in enumerate(kf.split(X), 1):

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=4,
        min_samples_leaf=25,
        max_features=0.7,
        random_state=42 + fold,
        n_jobs=-1
    )

    model.fit(X[tr], delta[tr])

    pred = model.predict(X[va])

    pred -= 0.002 * arms[:, 1:].sum(
        axis=1
    )[None, :]

    best = np.argmax(pred, axis=1)

    confidence = pred[
        np.arange(len(va)),
        best
    ]

    best_static = np.argmax(
        utility[tr].mean(axis=0)
    )

    static_ranks[va] = all_ranks[
        va,
        best_static
    ]

    selected = np.where(
        confidence > 0.01,
        best,
        0
    )

    chosen_arms[va] = selected
    predicted_gain[va] = confidence

    adaptive_ranks[va] = all_ranks[
        va,
        selected
    ]

    adaptive_scores[va] = np.einsum(
        "nmk,nm->nk",
        scores[va],
        arms[selected]
    )

    print(
        "Fold:", fold,
        "Baseline:", round(
            np.mean(base_ranks[va] <= 10), 4
        ),
        "Adaptive:", round(
            np.mean(adaptive_ranks[va] <= 10), 4
        )
    )

gain = (
    (base_ranks > 10)
    & (adaptive_ranks <= 10)
)

loss = (
    (base_ranks <= 10)
    & (adaptive_ranks > 10)
)

result = {
    "baseline": metrics(base_ranks),
    "oof_static": metrics(static_ranks),
    "oof_adaptive": metrics(adaptive_ranks),
    "fusion_arm_oracle": metrics(
        np.minimum(
            base_ranks,
            all_ranks.min(axis=1)
        )
    ),
    "gain": int(gain.sum()),
    "loss": int(loss.sum()),
    "net_gain": int(gain.sum() - loss.sum())
}

print("\n===== V141B FINAL =====")
print(json.dumps(result, indent=2))

print("\n===== SELECTED ARMS =====")

for arm in np.unique(chosen_arms):
    print(
        arms[arm].tolist(),
        int((chosen_arms == arm).sum())
    )

print("\n===== AVAILABLE RAW FEATURES =====")

if "feature_names" in d.files:
    for i, name in enumerate(d["feature_names"]):
        print(i, str(name))

if "features" in d.files:
    print("Feature shape:", d["features"].shape)

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    mask=mask,
    arms=arms,
    features=X,
    chosen_arms=chosen_arms,
    predicted_gain=predicted_gain,
    base_ranks=base_ranks,
    adaptive_ranks=adaptive_ranks,
    adaptive_scores=adaptive_scores,
    all_ranks=all_ranks,
    gain=gain,
    loss=loss
)

with open(OUT / "summary.json", "w") as f:
    json.dump(result, f, indent=2)
