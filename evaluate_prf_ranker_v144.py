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
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/prf_ranker_v144"
OUT.mkdir(parents=True, exist_ok=True)

d = np.load(
    ROOT / "outputs/independent_evidence_v121e2/fixed_holdout.npz",
    allow_pickle=True
)

v142 = np.load(
    ROOT / "outputs/contrastive_rerank_v142/results.npz",
    allow_pickle=True
)

v143 = np.load(
    ROOT / "outputs/discriminative_prf_v143/results.npz",
    allow_pickle=True
)

ids = d["ids"]
gold = d["gold"].reshape(-1)
mask = d["mask"].astype(bool)
groups = d["global_indices"].reshape(-1)

raw = np.asarray(d["features"], dtype=np.float32)
base = np.asarray(d["combined_scores"], dtype=np.float64)

names = [str(x) for x in d["feature_names"]]

signals = np.asarray(
    v143["signal_matrix"],
    dtype=np.float32
)

signal_names = [
    str(x) for x in v143["signal_names"]
]

n, k = ids.shape

assert np.array_equal(ids, v142["ids"])
assert np.array_equal(ids, v143["ids"])
assert np.array_equal(gold, v143["gold"])
assert np.array_equal(gold, v142["gold"])
assert np.array_equal(mask, v143["mask"])
assert np.array_equal(mask, v142["mask"])
assert np.array_equal(groups, v143["global_indices"])
assert mask.all()
assert np.isfinite(base).all()

raw = np.where(np.isfinite(raw), raw, 0)
signals = np.where(np.isfinite(signals), signals, 0)

print("===== V144 DATA STATUS =====")
print("Queries:", n)
print("Candidates:", k)
print("Raw features:", raw.shape)
print("PRF features:", signals.shape)
print("Signal names:", signal_names)

def zscore(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True) + 1e-8
    )

def ranks_from_order(order):
    ranked = np.take_along_axis(ids, order, axis=1)
    valid = np.take_along_axis(mask, order, axis=1)

    hit = (
        (ranked == gold[:, None])
        & valid
    )

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        k + 1
    )

original_order = np.argsort(
    -base,
    axis=1,
    kind="stable"
)

v142_order = v143["base_order"]
v142_ranks = ranks_from_order(v142_order)

assert np.isclose(
    np.mean(v142_ranks <= 10), 0.719
)

TOP = 50

top_idx = original_order[:, :TOP]

assert np.array_equal(
    top_idx,
    v142["top_idx"]
)

top_ids = np.take_along_axis(
    ids, top_idx, axis=1
)

top_mask = np.take_along_axis(
    mask, top_idx, axis=1
)

top_base = np.take_along_axis(
    base, top_idx, axis=1
)

top_raw = np.take_along_axis(
    raw,
    top_idx[:, :, None],
    axis=1
)

signals_z = zscore(signals)

core_names = [
    "standard_prf",
    "contrastive_prf",
    "agreement_prf",
    "review_anchored_prf"
]

core_idx = [
    signal_names.index(x)
    for x in core_names
]

prf_core = np.concatenate([
    signals[:, :, core_idx],
    signals_z[:, :, core_idx]
], axis=2)

prf_full = np.concatenate([
    signals,
    signals_z
], axis=2)

top_core = np.take_along_axis(
    prf_core,
    top_idx[:, :, None],
    axis=1
)

top_full = np.take_along_axis(
    prf_full,
    top_idx[:, :, None],
    axis=1
)

matrices = {
    "control": top_raw,
    "prf_core": np.concatenate([
        top_raw, top_core
    ], axis=2),
    "prf_full": np.concatenate([
        top_raw, top_full
    ], axis=2)
}

feature_names = {
    "control": names,
    "prf_core": (
        names
        + core_names
        + [x + "_z" for x in core_names]
    ),
    "prf_full": (
        names
        + signal_names
        + [x + "_z" for x in signal_names]
    )
}

labels = (
    (top_ids == gold[:, None])
    & top_mask
).astype(np.int32)

def training_arrays(rows, matrix):
    xs = []
    ys = []
    group_sizes = []

    for i in rows:
        valid = top_mask[i]

        if labels[i, valid].sum() == 0:
            continue

        if valid.sum() < 2:
            continue

        xs.append(matrix[i, valid])
        ys.append(labels[i, valid])
        group_sizes.append(int(valid.sum()))

    return (
        np.concatenate(xs),
        np.concatenate(ys),
        group_sizes
    )

splitter = GroupKFold(n_splits=5)

oof = {
    mode: np.zeros(
        (n, TOP), dtype=np.float64
    )
    for mode in matrices
}

importance = {
    mode: np.zeros(
        matrix.shape[2],
        dtype=np.float64
    )
    for mode, matrix in matrices.items()
}

for fold, (tr, va) in enumerate(
    splitter.split(ids, groups=groups), 1
):
    for mode, matrix in matrices.items():

        xt, yt, gt = training_arrays(
            tr, matrix
        )

        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            lambdarank_truncation_level=13,
            label_gain=[0, 1],
            n_estimators=250,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=60,
            reg_alpha=1.0,
            reg_lambda=5.0,
            colsample_bytree=0.75,
            random_state=42,
            n_jobs=4,
            verbosity=-1
        )

        model.fit(
            xt,
            yt,
            group=gt
        )

        pred = model.predict(
            matrix[va].reshape(
                -1, matrix.shape[2]
            )
        ).reshape(len(va), TOP)

        oof[mode][va] = pred

        importance[mode] += (
            model.booster_.feature_importance(
                importance_type="gain"
            )
        )

        print(
            "Fold:", fold,
            "Mode:", mode,
            "Features:", matrix.shape[2]
        )

def evaluate(ranks, reference=v142_ranks):
    gain = (
        (reference > 10)
        & (ranks <= 10)
    )

    loss = (
        (reference <= 10)
        & (ranks > 10)
    )

    result = {
        f"R@{j}": float(
            np.mean(ranks <= j)
        )
        for j in [1, 5, 10, 20, 30, 50, 100]
        if j <= k
    }

    result.update({
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    })

    return result

def create_order(pred, alpha=0.75):
    mixed = (
        (1 - alpha) * zscore(top_base)
        + alpha * zscore(pred)
    )

    protect = 5

    local = np.argsort(
        -mixed[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (n, protect)
    )

    local = np.concatenate([
        prefix,
        local
    ], axis=1)

    new_top = np.take_along_axis(
        top_idx, local, axis=1
    )

    return np.concatenate([
        new_top,
        original_order[:, TOP:]
    ], axis=1)

results = []
rank_bank = [v142_ranks]

print("\n===== V142 REFERENCE =====")
print(json.dumps(
    evaluate(v142_ranks),
    indent=2
))

control_order = create_order(
    oof["control"], alpha=0.75
)

control_ranks = ranks_from_order(
    control_order
)

print("\n===== CONTROL REPRODUCTION =====")
print(json.dumps(
    evaluate(control_ranks),
    indent=2
))

print(
    "Exact rank reproduction:",
    float(np.mean(
        control_ranks == v142_ranks
    ))
)

print("\n===== V144 FIXED CONFIGURATION =====")

for mode, pred in oof.items():
    order = create_order(
        pred,
        alpha=0.75
    )

    ranks = ranks_from_order(order)

    result = {
        "mode": mode,
        "alpha": 0.75,
        "protect_top": 5,
        **evaluate(ranks)
    }

    print(json.dumps(result))

print("\n===== DIAGNOSTIC WEIGHT SWEEP =====")

for mode, pred in oof.items():

    for alpha in [0.3, 0.5, 0.75, 1.0]:

        order = create_order(
            pred,
            alpha
        )

        ranks = ranks_from_order(order)

        result = {
            "mode": mode,
            "alpha": alpha,
            "protect_top": 5,
            **evaluate(ranks)
        }

        results.append(result)
        rank_bank.append(ranks)

results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

print("\n===== V144 TOP TRIALS =====")

for row in results:
    print(json.dumps(row))

print("\n===== PRF FEATURE IMPORTANCE =====")

for mode in ["prf_core", "prf_full"]:

    imp = importance[mode]
    fn = feature_names[mode]

    total = imp.sum()

    prf_total = float(
        imp[len(names):].sum()
    )

    print("\nMODE:", mode)
    print(
        "PRF importance share:",
        round(
            prf_total / max(total, 1e-8),
            6
        )
    )

    for j in np.argsort(-imp)[:25]:
        print(
            fn[j],
            round(float(imp[j]), 4)
        )

    print("PRF-only importance:")

    for j in range(len(names), len(fn)):
        print(
            fn[j],
            round(float(imp[j]), 4)
        )

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V144 DIAGNOSTIC ORACLE =====")
print(json.dumps(
    evaluate(oracle),
    indent=2
))

best = results[0]

best_order = create_order(
    oof[best["mode"]],
    best["alpha"]
)

best_ranks = ranks_from_order(
    best_order
)

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    mask=mask,
    global_indices=groups,
    top_idx=top_idx,
    base_ranks=v142_ranks,
    control_ranks=control_ranks,
    best_order=best_order,
    best_ranks=best_ranks,
    oracle_ranks=oracle,
    control_oof=oof["control"],
    prf_core_oof=oof["prf_core"],
    prf_full_oof=oof["prf_full"]
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "reference": evaluate(v142_ranks),
        "control": evaluate(control_ranks),
        "best": best,
        "oracle": evaluate(oracle),
        "trials": results
    }, f, indent=2)

print("\nSaved:", OUT)
print("Exploratory stacked OOF experiment.")
print("Nested cross-fitting or independent evaluation required.")
