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
import os
import json
import numpy as np
import lightgbm as lgb
from pathlib import Path
from catboost import CatBoostRanker
from scipy.stats import rankdata
from itertools import combinations

ROOT = Path(".")
SAVE = ROOT / "outputs/multi_objective_v5"
SAVE.mkdir(parents=True, exist_ok=True)

THREADS = min(12, os.cpu_count() or 4)

with np.load(
    ROOT / "outputs/ranking_loss_comparison_v1/shared_features.npz",
    allow_pickle=False
) as d:
    X = d["X"]
    mask = d["mask"].astype(bool)
    y = d["y"]
    VX = d["val_X"]
    VM = d["val_mask"].astype(bool)
    IDS = d["val_ids"]
    GOLD = d["val_gold"]

with np.load(
    ROOT / "outputs/boundary_confidence_v4/validation_results.npz",
    allow_pickle=False
) as d:
    BASE = d["predictions"]
    assert np.array_equal(GOLD, d["gold"]), "Validation alignment mismatch"

print("===== DATA =====")
print("X:", X.shape)
print("Validation:", VX.shape)
print("Target range:", y.min(), y.max())

assert y.ndim == 1
assert len(y) == len(X)

if not np.all((y >= 0) & (y < X.shape[1])):
    raise ValueError("Training target is not a valid candidate index")

y = y.astype(np.int64)

if not np.all(mask[np.arange(len(y)), y]):
    raise ValueError("Training target points to a masked candidate")

Y = np.zeros(mask.shape, dtype=np.int32)
Y[np.arange(len(y)), y] = 1

train_x = X[mask]
train_y = Y[mask]
groups = mask.sum(axis=1).astype(int)

val_x = VX[VM]

print("Train pairs:", len(train_x))
print("Positive labels:", train_y.sum())

rng = np.random.default_rng(42)
split = rng.permutation(len(GOLD))
tune = split[:len(split)//2]
holdout = split[len(split)//2:]

def recall(pred, idx):
    return np.mean(
        np.any(pred[idx] == GOLD[idx, None], axis=1)
    )

def predict_ids(scores):
    scores = np.where(VM, scores, -np.inf)
    order = np.argsort(-scores, axis=1)[:, :10]
    pred = np.take_along_axis(IDS, order, axis=1)
    valid = np.take_along_axis(VM, order, axis=1)
    return np.where(valid, pred, -1)

def expand(raw):
    scores = np.full(VM.shape, -np.inf, dtype=np.float32)
    scores[VM] = raw
    return scores

def normalize(scores):
    result = np.zeros(scores.shape, dtype=np.float32)
    for q in range(len(scores)):
        valid = VM[q]
        n = valid.sum()
        if n:
            result[q, valid] = rankdata(
                scores[q, valid],
                method="average"
            ) / n
    return result

def report(name, pred):
    hits = np.any(pred == GOLD[:, None], axis=1)
    base_hits = np.any(BASE == GOLD[:, None], axis=1)
    gained = np.sum(hits & ~base_hits)
    lost = np.sum(~hits & base_hits)
    print(
        f"{name:25s} "
        f"full={recall(pred, np.arange(len(GOLD))):.4f} "
        f"tune={recall(pred, tune):.4f} "
        f"holdout={recall(pred, holdout):.4f} "
        f"gain={gained} loss={lost}",
        flush=True
    )

print("\n===== BASELINE =====")
report("V4", BASE)

scores = {}

params = dict(
    n_estimators=450,
    learning_rate=0.035,
    num_leaves=31,
    min_child_samples=50,
    reg_lambda=2.0,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=THREADS,
    verbosity=-1
)

for metric in ["ndcg", "map"]:
    name = f"lambdamart_{metric}"
    print(f"\n===== TRAIN {name} =====", flush=True)

    objective = "lambdarank" if metric == "ndcg" else "rank_xendcg"

    model = lgb.LGBMRanker(
        objective=objective,
        metric=metric,
        lambdarank_truncation_level=20,
        **params
    )

    model.fit(
        train_x,
        train_y,
        group=groups
    )

    raw = model.predict(val_x)
    scores[name] = expand(raw)
    model.booster_.save_model(str(SAVE / f"{name}.txt"))
    report(name, predict_ids(scores[name]))

print("\n===== TRAIN BINARY =====", flush=True)

binary = lgb.LGBMClassifier(
    objective="binary",
    scale_pos_weight=30,
    **params
)

binary.fit(train_x, train_y)

scores["binary"] = expand(
    binary.predict_proba(val_x)[:, 1]
)

binary.booster_.save_model(str(SAVE / "binary.txt"))
report("binary", predict_ids(scores["binary"]))

print("\n===== TRAIN CATBOOST =====", flush=True)

group_ids = np.repeat(
    np.arange(len(groups)),
    groups
)

cat = CatBoostRanker(
    loss_function="PairLogit",
    iterations=350,
    depth=6,
    learning_rate=0.05,
    random_seed=42,
    thread_count=THREADS,
    task_type="CPU",
    verbose=50,
    allow_writing_files=False
)

cat.fit(
    train_x,
    train_y,
    group_id=group_ids
)

scores["catboost"] = expand(cat.predict(val_x))
cat.save_model(str(SAVE / "catboost.cbm"))
report("catboost", predict_ids(scores["catboost"]))

print("\n===== FUSION SEARCH =====")

normalized = {
    name: normalize(s)
    for name, s in scores.items()
}

best_score = -1
best_name = None
best_scores = None
best_weights = None

def consider(name, fused, weights):
    global best_score, best_name, best_scores, best_weights

    pred = predict_ids(fused)
    score = recall(pred, tune)

    if score > best_score:
        best_score = score
        best_name = name
        best_scores = fused.copy()
        best_weights = weights.copy()

for name, s in normalized.items():
    consider(name, s, {name: 1.0})

for a, b in combinations(normalized, 2):
    for w in [0.25, 0.5, 0.75]:
        fused = w * normalized[a] + (1-w) * normalized[b]
        consider(
            f"{a}+{b}:{w}",
            fused,
            {a: w, b: 1-w}
        )

for n in [3, 4]:
    for names in combinations(normalized, n):
        fused = np.mean(
            [normalized[name] for name in names],
            axis=0
        )
        consider(
            "+".join(names),
            fused,
            {name: 1/n for name in names}
        )

print("\n===== BEST FUSION =====")
print(best_name)
print("Weights:", best_weights)

best_pred = predict_ids(best_scores)
report("V5 FUSION", best_pred)

print("\n===== V4 + V5 FUSION =====")

base_score = np.zeros(VM.shape, dtype=np.float32)

for q in range(len(BASE)):
    for rank, pid in enumerate(BASE[q]):
        base_score[q, IDS[q] == pid] = (10-rank)/10

best_alpha = None
best_tune = -1

for alpha in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
    mixed = (1-alpha)*base_score + alpha*best_scores
    pred = predict_ids(mixed)
    result = recall(pred, tune)

    if result > best_tune:
        best_tune = result
        best_alpha = alpha

final_scores = (
    (1-best_alpha)*base_score
    + best_alpha*best_scores
)

final_pred = predict_ids(final_scores)

print("Selected alpha:", best_alpha)
report("V4 + V5", final_pred)

np.savez_compressed(
    SAVE / "validation_results.npz",
    gold=GOLD,
    predictions=final_pred,
    v5_predictions=best_pred,
    baseline_predictions=BASE,
    scores=final_scores,
    val_ids=IDS,
    tune_indices=tune,
    holdout_indices=holdout,
    **{f"score_{k}": v for k,v in scores.items()}
)

summary = {
    "best_fusion": best_name,
    "weights": best_weights,
    "alpha": best_alpha,
    "v4_full": float(recall(BASE, np.arange(len(GOLD)))),
    "v5_full": float(recall(final_pred, np.arange(len(GOLD)))),
    "v4_holdout": float(recall(BASE, holdout)),
    "v5_holdout": float(recall(final_pred, holdout))
}

with open(SAVE / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\n===== FINISHED =====")
