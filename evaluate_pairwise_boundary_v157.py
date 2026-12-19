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

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "pairwise_boundary_v157"
OUT.mkdir(parents=True, exist_ok=True)

TOP = 50
PROTECT = 5
THRESHOLD = 0.65

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

tune_sem = load(
    O / "bidirectional_alignment_v153/tune_features.npz"
)

hold_sem = load(
    O / "bidirectional_alignment_v153/holdout_features.npz"
)

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

assert not (
    set(tune["global_indices"])
    & set(hold["global_indices"])
)

assert not (
    set(tune["gold"])
    & set(hold["gold"])
)

for d, s in [
    (tune, tune_sem),
    (hold, hold_sem)
]:
    assert np.array_equal(
        d["ids"], s["ids"]
    )
    assert np.array_equal(
        d["global_indices"],
        s["global_indices"]
    )
    assert d["mask"].all()

assert np.array_equal(
    tune_sem["feature_names"],
    hold_sem["feature_names"]
)

raw_names = [
    str(x) for x in tune["feature_names"]
]

selected_names = [
    "ce_raw",
    "ce_z",
    "ce_margin_best",
    "ce_rank",
    "ce_rr",
    "retrieval_raw",
    "retrieval_z",
    "retrieval_rank",
    "retrieval_rr",
    "ce_retrieval_abs_gap",
    "agreement_top10",
    "agreement_top20",
    "source_best_rank",
    "source_mean_rank",
    "source_rank_std",
    "source_rr_sum",
    "title_idf_match",
    "title_query_coverage",
    "title_product_coverage",
    "title_review_max",
    "title_review_agreement",
    "full_idf_match",
    "full_query_coverage",
    "full_review_max",
    "full_review_agreement",
    "feature_query_coverage",
    "description_query_coverage",
    "rare_query_coverage",
    "numeric_query_coverage",
    "model_query_coverage"
]

selected_names = [
    name for name in selected_names
    if name in raw_names
]

selected_idx = [
    raw_names.index(name)
    for name in selected_names
]

assert len(selected_idx) >= 20

def clean(x):
    return np.nan_to_num(
        x.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

def normalize(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True) + 1e-8
    )

def prepare(d, semantic, score_key):

    ids = d["ids"]
    gold = d["gold"].reshape(-1)
    score = clean(d[score_key])

    order = np.argsort(
        -score,
        axis=1,
        kind="stable"
    )

    ranked_ids = np.take_along_axis(
        ids, order, axis=1
    )

    raw = clean(
        d["features"][:, :, selected_idx]
    )

    sem = clean(
        semantic["features"]
    )

    raw = np.concatenate([
        raw,
        normalize(raw),
        normalize(score)[:, :, None]
    ], axis=2)

    sem = np.concatenate([
        sem,
        normalize(sem)
    ], axis=2)

    raw = np.take_along_axis(
        raw,
        order[:, :, None],
        axis=1
    )

    sem = np.take_along_axis(
        sem,
        order[:, :, None],
        axis=1
    )

    n, k = ids.shape

    position = np.broadcast_to(
        np.arange(1, k + 1)[None, :],
        (n, k)
    ).astype(np.float32)

    position_features = np.stack([
        position / k,
        1.0 / position,
        np.log1p(position)
    ], axis=2)

    raw = np.concatenate([
        raw,
        position_features
    ], axis=2)

    return {
        "ids": ranked_ids,
        "gold": gold,
        "raw": raw,
        "semantic": np.concatenate([
            raw, sem
        ], axis=2)
    }

tr = prepare(
    tune, tune_sem, "combined_oof"
)

va = prepare(
    hold, hold_sem, "combined_scores"
)

def ranks_of(ids, gold):

    hits = ids == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

base_ranks = ranks_of(
    va["ids"], va["gold"]
)

def evaluate(ranks):

    gain = (
        (base_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (base_ranks <= 10)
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
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def pair_features(a, b):

    return np.concatenate([
        a - b,
        a,
        b,
        np.abs(a - b)
    ], axis=-1).astype(np.float32)

def build_pairs(data, key):

    xs = []
    ys = []
    weights = []
    used = 0

    for i in range(len(data["ids"])):

        ranked = data["ids"][i]
        gold = data["gold"][i]
        x = data[key][i]

        pos = np.flatnonzero(
            ranked == gold
        )

        if len(pos) != 1:
            continue

        p = int(pos[0])

        if p < PROTECT or p >= TOP:
            continue

        if p < 10:
            negatives = [
                j for j in range(10, TOP)
            ]
        else:
            negatives = [
                j for j in range(PROTECT, 10)
            ]

        positives = np.broadcast_to(
            x[p][None, :],
            (len(negatives), x.shape[1])
        )

        negative_x = x[negatives]

        f1 = pair_features(
            positives, negative_x
        )

        f0 = pair_features(
            negative_x, positives
        )

        xs.extend([f1, f0])

        ys.extend([
            np.ones(len(negatives), dtype=np.int32),
            np.zeros(len(negatives), dtype=np.int32)
        ])

        w = np.full(
            len(negatives),
            1.0 / (2 * len(negatives)),
            dtype=np.float32
        )

        weights.extend([w, w])

        used += 1

    X = np.concatenate(xs)
    y = np.concatenate(ys)
    w = np.concatenate(weights)

    w /= w.mean()

    return X, y, w, used

def predict_preference(model, a, b):

    forward = model.predict_proba(
        pair_features(a, b)
    )[:, 1]

    reverse = model.predict_proba(
        pair_features(b, a)
    )[:, 1]

    return (
        forward + 1.0 - reverse
    ) / 2.0

def predict_swaps(model, data, key):

    n = len(data["ids"])

    replacement = data["ids"].copy()

    best_scores = np.zeros(
        n, dtype=np.float32
    )

    challenger_positions = np.full(
        n, -1, dtype=np.int32
    )

    incumbent_positions = np.full(
        n, -1, dtype=np.int32
    )

    for i in range(n):

        x = data[key][i]

        challenger = np.repeat(
            np.arange(10, TOP),
            10 - PROTECT
        )

        incumbent = np.tile(
            np.arange(PROTECT, 10),
            TOP - 10
        )

        probability = predict_preference(
            model,
            x[challenger],
            x[incumbent]
        )

        j = int(np.argmax(probability))

        best_scores[i] = probability[j]

        challenger_positions[i] = (
            challenger[j]
        )

        incumbent_positions[i] = (
            incumbent[j]
        )

        if probability[j] < THRESHOLD:
            continue

        a = challenger[j]
        b = incumbent[j]

        replacement[i, a], replacement[i, b] = (
            replacement[i, b],
            replacement[i, a]
        )

    return (
        replacement,
        best_scores,
        challenger_positions,
        incumbent_positions
    )

print("===== V157 DATA STATUS =====")
print("Tune:", tr["ids"].shape)
print("Holdout:", va["ids"].shape)
print("Selected original features:", len(selected_idx))
print("Shared gold products:", 0)
print("Fixed replacement threshold:", THRESHOLD)

print("\n===== V157 MATCHED BASELINE =====")

print(json.dumps(
    evaluate(base_ranks), indent=2
))

results = []
saved = {}
rank_bank = [base_ranks]

for key in ["raw", "semantic"]:

    X, y, w, used = build_pairs(
        tr, key
    )

    print("\n===== TRAINING:", key, "=====")
    print("Training groups:", used)
    print("Pairwise samples:", X.shape)
    print("Positive fraction:", float(y.mean()))

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=200,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=80,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.75,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        X, y,
        sample_weight=w
    )

    ranked, confidence, ch, inc = (
        predict_swaps(
            model, va, key
        )
    )

    ranks = ranks_of(
        ranked,
        va["gold"]
    )

    modified = confidence >= THRESHOLD

    result = {
        "mode": key,
        "modified_queries": int(modified.sum()),
        "mean_preference": float(confidence.mean()),
        **evaluate(ranks)
    }

    results.append(result)
    rank_bank.append(ranks)

    saved[f"{key}_ranked"] = ranked
    saved[f"{key}_ranks"] = ranks
    saved[f"{key}_confidence"] = confidence
    saved[f"{key}_challenger"] = ch
    saved[f"{key}_incumbent"] = inc

    print(json.dumps(result, indent=2))

    model.booster_.save_model(
        str(OUT / f"{key}_model.txt")
    )

print("\n===== V157 MATCHED ABLATION =====")

for result in results:
    print(json.dumps(result))

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

previous = load(
    O / "existing_model_complementarity_v156/results.npz"
)

assert np.array_equal(
    hold["ids"],
    previous["ids"]
)

assert np.array_equal(
    hold["gold"],
    previous["gold"]
)

assert np.array_equal(
    hold["global_indices"],
    previous["global_indices"]
)

old_oracle = previous["global_oracle"]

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
print(json.dumps(oracle_summary, indent=2))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold["gold"],
    global_indices=hold["global_indices"],
    baseline_ranks=base_ranks,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "baseline": evaluate(base_ranks),
        "results": results,
        "global_oracle": oracle_summary
    }, f, indent=2)

print("\nSaved:", OUT)
print("CPU pairwise training completed.")
print("Development evaluation only.")
