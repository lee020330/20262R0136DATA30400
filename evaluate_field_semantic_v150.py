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
O = ROOT / "outputs"
OUT = O / "field_semantic_v150"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
) as d:

    ids = d["ids"].copy()
    gold = d["gold"].reshape(-1).copy()
    groups = d["global_indices"].reshape(-1).copy()
    mask = d["mask"].astype(bool)
    base = d["combined_scores"].copy()
    raw = d["features"].astype(np.float32)
    raw_names = list(d["feature_names"])

with np.load(
    O / "discriminative_prf_v143/results.npz"
) as d:

    assert np.array_equal(ids, d["ids"])
    assert np.array_equal(gold, d["gold"])
    assert np.array_equal(groups, d["global_indices"])

    v142_order = d["base_order"].copy()
    v142_ranks = d["base_ranks"].copy()

n, k = ids.shape

assert mask.all()
assert np.isfinite(base).all()

raw = np.nan_to_num(
    raw,
    nan=0,
    posinf=0,
    neginf=0
)

lookup = [
    {
        int(item): j
        for j, item in enumerate(row)
    }
    for row in ids
]

group_lookup = {
    int(g): i
    for i, g in enumerate(groups)
}

features = {}
source_report = []

def add_feature(
    name,
    source_ids,
    values,
    available,
    mappings
):

    aligned = np.full(
        (n, k),
        np.nan,
        dtype=np.float32
    )

    for i, j in mappings:

        valid = (
            available[j]
            & np.isfinite(values[j])
        )

        for p in np.flatnonzero(valid):

            target = lookup[i].get(
                int(source_ids[j, p])
            )

            if target is not None:
                aligned[i, target] = values[j, p]

    valid = np.isfinite(aligned)

    if not valid.any():
        return

    coverage = float(valid.mean())

    gold_coverage = int(
        (
            valid
            & (ids == gold[:, None])
        ).any(axis=1).sum()
    )

    print(json.dumps({
        "feature": name,
        "coverage": coverage,
        "gold_coverage": gold_coverage,
        "matched_queries": int(
            valid.any(axis=1).sum()
        )
    }))

    features[name] = aligned

patterns = [
    "field_holdout_v118c*/**/*.npz",
    "field_late_bert_v90/**/field_scores.npz",
    "review_late_bert_v91/**/field_scores.npz",
    "idf_late_bert_v89/**/late_scores.npz",
    "late_bert_v88/**/late_scores.npz",
    "late_fusion_v92/late_ranks.npz",
    "late_interaction_v18/scores_2000.npz"
]

paths = sorted(set(
    p
    for pattern in patterns
    for p in O.glob(pattern)
))

print("===== SEMANTIC SOURCE INVENTORY =====")

for path in paths:

    print("\nSOURCE:", path.relative_to(O))

    with np.load(
        path,
        allow_pickle=False
    ) as d:

        if not all(
            x in d.files
            for x in ["ids", "gold", "global_indices"]
        ):

            print(
                "SKIPPED: verified global mapping unavailable"
            )
            continue

        sg = d["global_indices"].reshape(-1)
        sy = d["gold"].reshape(-1)
        si = d["ids"]

        if (
            si.ndim != 2
            or len(si) != len(sg)
            or len(sy) != len(sg)
        ):
            print("SKIPPED: incompatible shapes")
            continue

        if len(np.unique(sg)) != len(sg):
            print("SKIPPED: duplicate query IDs")
            continue

        mappings = [
            (group_lookup[int(g)], j)
            for j, g in enumerate(sg)
            if int(g) in group_lookup
        ]

        if not mappings:
            print("SKIPPED: no matching queries")
            continue

        if any(
            gold[i] != sy[j]
            for i, j in mappings
        ):
            print("SKIPPED: gold mismatch")
            continue

        print("Matched queries:", len(mappings))

        prefix = (
            str(path.relative_to(O))
            .replace("\\", "_")
            .replace("/", "_")
            .replace(".npz", "")
        )

        source_report.append({
            "file": str(path.relative_to(O)),
            "matched_queries": len(mappings)
        })

        for key in d.files:

            x = d[key]

            if not np.issubdtype(
                x.dtype,
                np.floating
            ):
                continue

            if x.ndim not in [2, 3]:
                continue

            if x.shape[:2] != si.shape:
                continue

            valid = (
                (si >= 0)
                & (si < 50000)
            )

            if "mask" in d.files:
                if d["mask"].shape == si.shape:
                    valid &= d["mask"].astype(bool)

            if x.ndim == 2:

                add_feature(
                    prefix + "_" + key,
                    si,
                    x,
                    valid,
                    mappings
                )

            else:

                field_names = [
                    str(j)
                    for j in range(x.shape[2])
                ]

                if "fields" in d.files:

                    f = list(d["fields"])

                    if len(f) == x.shape[2]:
                        field_names = [
                            str(t) for t in f
                        ]

                available = (
                    d["available"]
                    if "available" in d.files
                    else None
                )

                for j, field in enumerate(
                    field_names
                ):

                    m = valid.copy()

                    if (
                        available is not None
                        and available.shape == x.shape
                    ):
                        m &= available[:, :, j].astype(bool)

                    add_feature(
                        prefix + "_" + key + "_" + field,
                        si,
                        x[:, :, j],
                        m,
                        mappings
                    )

print("\n===== FEATURE COVERAGE =====")

usable = {
    name: x
    for name, x in features.items()
    if np.isfinite(x).mean() >= 0.5
}

print("Available features:", len(features))
print("Usable features:", len(usable))

if not usable:

    print("\nNO VERIFIED SEMANTIC CACHE.")
    print("Do not start GPU inference yet.")
    print("Existing source scripts must be checked.")

    raise SystemExit(0)

def normalize(x):

    good = np.isfinite(x)

    count = np.maximum(
        good.sum(axis=1, keepdims=True),
        1
    )

    mean = (
        np.where(good, x, 0).sum(
            axis=1, keepdims=True
        ) / count
    )

    centered = np.where(
        good, x - mean, 0
    )

    std = np.sqrt(
        (centered ** 2).sum(
            axis=1, keepdims=True
        ) / count
    )

    return np.where(
        good,
        centered / (std + 1e-8),
        np.nan
    ).astype(np.float32)

def ranks_from_order(order):

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        k + 1
    )

assert np.array_equal(
    ranks_from_order(v142_order),
    v142_ranks
)

base_order = np.argsort(
    -base,
    axis=1,
    kind="stable"
)

base_ranks = ranks_from_order(base_order)

def metrics(ranks):

    gain = (
        (v142_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (v142_ranks <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{j}": float(
                np.mean(ranks <= j)
            )
            for j in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

semantic_names = list(usable)

semantic = np.stack([
    usable[name]
    for name in semantic_names
], axis=2)

semantic_z = np.stack([
    normalize(usable[name])
    for name in semantic_names
], axis=2)

X_control = raw

X_semantic = np.concatenate([
    raw,
    semantic,
    semantic_z
], axis=2).astype(np.float32)

print("\n===== V150 DATA STATUS =====")
print("Control:", X_control.shape)
print("Semantic:", X_semantic.shape)
print("Original R10:", np.mean(base_ranks <= 10))
print("V142 R10:", np.mean(v142_ranks <= 10))

TOP = 50

top_idx = base_order[:, :TOP]

top_ids = np.take_along_axis(
    ids, top_idx, axis=1
)

top_base = np.take_along_axis(
    base, top_idx, axis=1
)

labels = (
    top_ids == gold[:, None]
).astype(np.int32)

folds = list(
    GroupKFold(n_splits=5).split(
        ids,
        groups=gold
    )
)

matrices = {
    "control": X_control,
    "semantic": X_semantic
}

oof = {}
importance = {}

for mode, matrix in matrices.items():

    x = np.take_along_axis(
        matrix,
        top_idx[:, :, None],
        axis=1
    )

    predictions = np.zeros(
        (n, TOP),
        dtype=np.float32
    )

    imp = np.zeros(
        matrix.shape[2]
    )

    for fold, (tr, va) in enumerate(
        folds, 1
    ):

        valid_rows = tr[
            labels[tr].any(axis=1)
        ]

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
            x[valid_rows].reshape(
                -1, x.shape[2]
            ),
            labels[valid_rows].reshape(-1),
            group=np.full(
                len(valid_rows),
                TOP,
                dtype=np.int32
            )
        )

        predictions[va] = model.predict(
            x[va].reshape(
                -1, x.shape[2]
            )
        ).reshape(len(va), TOP)

        imp += model.booster_.feature_importance(
            importance_type="gain"
        )

        print(mode, "Fold:", fold)

    oof[mode] = predictions
    importance[mode] = imp

def protected_order(
    score,
    protect=5
):

    local = np.argsort(
        -score[:, protect:],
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

    top = np.take_along_axis(
        top_idx, local, axis=1
    )

    return np.concatenate([
        top,
        base_order[:, TOP:]
    ], axis=1)

results = []
orders = {}
rank_bank = [v142_ranks]

print("\n===== FIXED MATCHED ABLATION =====")

for mode, predictions in oof.items():

    score = (
        0.25 * normalize(top_base)
        + 0.75 * normalize(predictions)
    )

    order = protected_order(
        score,
        protect=5
    )

    ranks = ranks_from_order(order)

    print(json.dumps({
        "mode": mode,
        **metrics(ranks)
    }))

print("\n===== V150 WEIGHT SWEEP =====")

for mode, predictions in oof.items():

    for alpha in [0.3, 0.5, 0.75, 1.0]:

        score = (
            (1 - alpha) * normalize(top_base)
            + alpha * normalize(predictions)
        )

        for protect in [0, 3, 5]:

            order = protected_order(
                score,
                protect
            )

            ranks = ranks_from_order(order)

            name = f"{mode}_{alpha}_{protect}"

            orders[name] = order
            rank_bank.append(ranks)

            results.append({
                "name": name,
                "mode": mode,
                "alpha": alpha,
                "protect_top": protect,
                **metrics(ranks)
            })

results.sort(
    key=lambda x: (
        x["R@10"],
        -x["loss"]
    ),
    reverse=True
)

for row in results[:12]:
    print(json.dumps(row))

print("\n===== SEMANTIC FEATURE IMPORTANCE =====")

names = (
    raw_names
    + semantic_names
    + [x + "_z" for x in semantic_names]
)

imp = importance["semantic"]

print(
    "Semantic importance share:",
    float(
        imp[len(raw_names):].sum()
        / max(imp.sum(), 1e-8)
    )
)

for j in np.argsort(-imp)[:30]:

    print(
        names[j],
        round(float(imp[j]), 4)
    )

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V150 ORACLE =====")
print(json.dumps(
    metrics(oracle),
    indent=2
))

previous_path = (
    O / "global_oracle_v149a/results.npz"
)

with np.load(previous_path) as d:

    assert np.array_equal(
        groups, d["global_indices"]
    )

    assert np.array_equal(
        gold, d["gold"]
    )

    previous_oracle = d["global_oracle"]

global_oracle = np.minimum(
    previous_oracle,
    oracle
)

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps({
    "previous_R10": float(
        np.mean(previous_oracle <= 10)
    ),
    "updated_R10": float(
        np.mean(global_oracle <= 10)
    ),
    "new_unique_hits": int(
        (
            (previous_oracle > 10)
            & (oracle <= 10)
        ).sum()
    )
}, indent=2))

best = results[0]

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    semantic_features=semantic,
    semantic_names=np.asarray(
        semantic_names
    ),
    control_oof=oof["control"],
    semantic_oof=oof["semantic"],
    best_order=orders[best["name"]],
    oracle_ranks=oracle,
    global_oracle=global_oracle
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "sources": source_report,
        "baseline": metrics(v142_ranks),
        "results": results,
        "oracle": metrics(oracle),
        "updated_global_R10": float(
            np.mean(global_oracle <= 10)
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Exploratory evaluation only.")
print("Independent validation required.")
