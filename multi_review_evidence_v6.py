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
import json
import re
import html
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import rankdata

SAVE = Path("outputs/multi_review_evidence_v6")
SAVE.mkdir(parents=True, exist_ok=True)

def load_json(name):
    with open(Path("data") / name, encoding="utf-8-sig") as f:
        return json.load(f)

catalog = load_json("catalog.json")
train = load_json("train_gold.json")

def item_num(value):
    return int(str(value).lstrip("I"))

def clean(text):
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[VIDEOID:.*?\]\]", " ", text)
    return text.lower()

products = {item_num(p["item_id"]): p for p in catalog}

assert len(products) == len(catalog)
assert all(
    item_num(p["item_id"]) == i
    for i, p in enumerate(catalog)
), "Catalog ID mapping needs verification"

with np.load("outputs/boundary_confidence_v4/validation_results.npz") as d:
    gold = d["gold"]
    base = d["predictions"]

with np.load("outputs/ranking_loss_comparison_v1/shared_features.npz") as d:
    ids = d["val_ids"]
    mask = d["val_mask"].astype(bool)
    assert np.array_equal(gold, d["val_gold"])

with np.load("outputs/multi_objective_v5/validation_results.npz") as d:
    assert np.array_equal(gold, d["gold"])
    cat_scores = d["score_catboost"]
    tune = d["tune_indices"]
    holdout = d["holdout_indices"]

lookup = defaultdict(list)

for q in train:
    lookup[item_num(q["item_id"])].append(q)

queries = []

for g in gold:
    rows = lookup[int(g)]
    queries.append(rows[0] if len(rows) == 1 else None)

covered = np.array([q is not None for q in queries])

print("===== ALIGNMENT =====")
print("Unique query matches:", covered.sum())
print("Ambiguous or missing:", (~covered).sum())

if covered.mean() < 0.5:
    raise RuntimeError("Exact validation query indices are required")

assert np.all((ids[mask] >= 0) & (ids[mask] < len(catalog)))

titles = [
    clean(p.get("title", ""))
    for p in catalog
]

documents = [
    clean(" ".join(str(p.get(k, "")) for k in [
        "title", "store", "features", "description"
    ]))
    for p in catalog
]

print("\n===== BUILD TFIDF =====", flush=True)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=250000,
    sublinear_tf=True,
    dtype=np.float32,
    stop_words="english",
    token_pattern=r"(?u)\b[\w][\w.-]*\b"
)

D = vectorizer.fit_transform(documents)
T = vectorizer.transform(titles)

idf = vectorizer.idf_
rare = idf >= np.quantile(idf, 0.85)

DR = D[:, rare]

names = [
    "doc_max",
    "doc_mean",
    "title_max",
    "title_mean",
    "rare_max",
    "rare_mean",
    "rare_support"
]

features = np.zeros(
    (len(gold), ids.shape[1], len(names)),
    dtype=np.float32
)

print("\n===== EXTRACT REVIEW EVIDENCE =====", flush=True)

for i, q in enumerate(queries):

    if q is None:
        continue

    valid = np.flatnonzero(mask[i])

    if not len(valid):
        continue

    candidate_ids = ids[i, valid]

    reviews = [
        clean(r.get("text", ""))
        for r in q.get("reviews", [])
        if r.get("text")
    ]

    if not reviews:
        continue

    Q = vectorizer.transform(reviews)

    doc_sim = (Q @ D[candidate_ids].T).toarray()
    title_sim = (Q @ T[candidate_ids].T).toarray()

    rare_sim = (
        Q[:, rare] @ DR[candidate_ids].T
    ).toarray()

    features[i, valid, 0] = doc_sim.max(axis=0)
    features[i, valid, 1] = doc_sim.mean(axis=0)
    features[i, valid, 2] = title_sim.max(axis=0)
    features[i, valid, 3] = title_sim.mean(axis=0)
    features[i, valid, 4] = rare_sim.max(axis=0)
    features[i, valid, 5] = rare_sim.mean(axis=0)
    features[i, valid, 6] = (rare_sim > 0).mean(axis=0)

    if (i + 1) % 200 == 0:
        print(f"Processed {i+1}/{len(gold)}", flush=True)

np.savez_compressed(
    SAVE / "evidence_features.npz",
    features=features,
    names=np.array(names),
    gold=gold,
    val_ids=ids,
    val_mask=mask,
    covered=covered
)

def normalize(scores):
    out = np.zeros(scores.shape, dtype=np.float32)

    for i in range(len(scores)):
        valid = mask[i]

        if valid.any():
            out[i, valid] = rankdata(
                scores[i, valid],
                method="average"
            ) / valid.sum()

    return out

def predict(scores):
    scores = np.where(mask, scores, -np.inf)
    order = np.argsort(-scores, axis=1)[:, :10]
    result = np.take_along_axis(ids, order, axis=1)
    valid = np.take_along_axis(mask, order, axis=1)
    result = np.where(valid, result, -1)
    result[~covered] = base[~covered]
    return result

def recall(pred, idx):
    return float(np.any(
        pred[idx] == gold[idx, None],
        axis=1
    ).mean())

def report(name, pred):
    hits = np.any(pred == gold[:, None], axis=1)
    baseline = np.any(base == gold[:, None], axis=1)

    print(
        f"{name:25s} "
        f"full={hits.mean():.4f} "
        f"tune={recall(pred,tune):.4f} "
        f"holdout={recall(pred,holdout):.4f} "
        f"gain={(hits & ~baseline).sum()} "
        f"loss={(~hits & baseline).sum()}",
        flush=True
    )

evidence = {
    name: normalize(features[:, :, i])
    for i, name in enumerate(names)
}

evidence["doc_combined"] = (
    evidence["doc_max"] +
    evidence["doc_mean"]
) / 2

evidence["title_combined"] = (
    evidence["title_max"] +
    evidence["title_mean"]
) / 2

evidence["rare_combined"] = (
    evidence["rare_max"] +
    evidence["rare_mean"] +
    evidence["rare_support"]
) / 3

evidence["all_combined"] = np.mean(
    [evidence[name] for name in names],
    axis=0
)

cat = normalize(cat_scores)

base_score = np.zeros(mask.shape, dtype=np.float32)

for i in range(len(base)):
    for j, pid in enumerate(base[i]):
        base_score[i, (ids[i] == pid) & mask[i]] = (10-j)/10

print("\n===== STANDALONE RESULTS =====")
report("V4", base)

for name, score in evidence.items():
    report(name, predict(score))

print("\n===== FUSION SEARCH =====", flush=True)

best_pred = base.copy()
best_tune = recall(base, tune)
best_config = {"model": "V4"}

for name, ev in evidence.items():
    print("Searching:", name, flush=True)

    for ew in [0.25, 0.5, 0.75, 1.0]:

        new_score = ew * ev + (1-ew) * cat

        for alpha in [
            0.05, 0.10, 0.15, 0.20,
            0.30, 0.40, 0.50, 0.75, 1.0
        ]:
            mixed = (
                (1-alpha)*base_score +
                alpha*new_score
            )

            pred = predict(mixed)
            result = recall(pred, tune)

            if result > best_tune:
                best_tune = result
                best_pred = pred.copy()
                best_config = {
                    "evidence": name,
                    "evidence_weight": ew,
                    "alpha": alpha
                }

print("\n===== BEST V6 =====")
print(best_config)

report("V4", base)
report("V6", best_pred)

np.savez_compressed(
    SAVE / "validation_results.npz",
    gold=gold,
    predictions=best_pred,
    baseline_predictions=base,
    covered=covered,
    tune_indices=tune,
    holdout_indices=holdout
)

summary = {
    "config": best_config,
    "covered_queries": int(covered.sum()),
    "v4_full": recall(base, np.arange(len(gold))),
    "v6_full": recall(best_pred, np.arange(len(gold))),
    "v4_holdout": recall(base, holdout),
    "v6_holdout": recall(best_pred, holdout)
}

with open(SAVE / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("\n===== FINISHED =====")
