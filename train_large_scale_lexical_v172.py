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
import time
import re
import html
import os

import numpy as np
import joblib
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "large_scale_lexical_v172"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_NEG = 31
START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def text(x):
    if isinstance(x, list):
        return " ".join(map(text, x))

    return re.sub(
        r"\s+", " ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

def normalize(x):
    return re.sub(
        r"(?<=\d)\s+(?=(?:gb|tb|mb|mm|cm|kg|mah|hz|watt|inch)\b)",
        "",
        text(x).lower()
    )

train = read(ROOT / "data/train_gold.json")
pids = read(O / "product_ids.json")

split_dir = O / "multi_review_attention_v16"

train_indices = np.load(
    split_dir / "train_indices.npy"
).reshape(-1)

train_gold = np.load(
    split_dir / "train_gold.npy"
).reshape(-1)

negatives = np.load(
    O / "attention_ranker_v16/hard_negatives.npy",
    allow_pickle=False
)

assert len(train_indices) == len(train_gold)

print("===== V172 TRAIN CACHE STATUS =====")
print("Training indices:", train_indices.shape)
print("Training gold:", train_gold.shape)
print("Hard negatives:", negatives.shape)

assert negatives.ndim == 2

assert negatives.shape[0] == len(train_indices), (
    "Hard-negative row alignment requires verification."
)

assert np.issubdtype(
    negatives.dtype, np.integer
)

assert (
    (negatives >= -1)
    & (negatives < len(pids))
).all()

for g, y in zip(train_indices, train_gold):

    assert train[int(g)]["item_id"] == pids[int(y)]

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v168 = load(
    O / "model_consensus_v168/results.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

for d in [tune, hold]:

    assert not np.intersect1d(
        train_indices,
        d["global_indices"]
    ).size

    assert not np.intersect1d(
        train_gold,
        d["gold"]
    ).size

    assert d["mask"].all()

assert np.array_equal(
    hold["ids"], v168["ids"]
)

assert np.array_equal(
    hold["ids"], v171["ids"]
)

assert np.array_equal(
    hold["global_indices"],
    v171["global_indices"]
)

assert np.array_equal(
    hold["gold"],
    v171["gold"]
)

assert np.array_equal(
    hold["global_indices"],
    v168["global_indices"]
)

assert np.array_equal(
    hold["gold"],
    v168["gold"]
)

print("Train/tune/holdout separation: verified")

index = joblib.load(
    O / "attribute_bm25_v164/bm25_index.joblib"
)

assert index["product_ids"] == pids

vectorizer = index["vectorizer"]
matrices = index["matrices"]
lengths = index["lengths"]
averages = index["averages"]
idf = index["idf"]

fields = [
    "title",
    "features",
    "description",
    "full"
]

terms = vectorizer.get_feature_names_out()

numeric = np.asarray([
    bool(re.search(r"\d", t))
    and " " not in t
    for t in terms
])

model_term = np.asarray([
    bool(re.search(r"\d", t))
    and bool(re.search(r"[a-z]", t))
    and " " not in t
    for t in terms
])

rare_threshold = float(
    np.quantile(idf, 0.80)
)

feature_names = []

for field in fields:

    for stat in [
        "mean",
        "max",
        "min",
        "top2",
        "std",
        "coverage"
    ]:

        feature_names.append(
            f"{field}_{stat}"
        )

feature_names.extend([
    "rare_coverage",
    "numeric_coverage",
    "model_coverage",
    "shared_review_coverage",
    "numeric_available",
    "model_available",
    "review_support_mean",
    "review_support_min"
])

D = len(feature_names)

def reviews(g):

    values = [
        normalize(r.get("text", ""))
        for r in train[int(g)]["reviews"]
        if isinstance(r, dict)
    ]

    return [
        v for v in values if v
    ][:5] or [""]

def coverage(present, weight):

    denom = float(weight.sum())

    if denom <= 1e-8:

        return np.zeros(
            len(present),
            dtype=np.float32
        )

    return present @ weight / denom

def features_for_query(g, candidate_ids):

    rr = reviews(g)

    q = vectorizer.transform(rr)

    qt = np.unique(q.indices)

    if not len(qt):

        return np.zeros(
            (len(candidate_ids), D),
            dtype=np.float32
        )

    qp = (
        q[:, qt].toarray() > 0
    ).astype(np.float32)

    weights = idf[qt]

    review_counts = qp.sum(axis=0)

    columns = []

    full_present = None

    for field in fields:

        tf = (
            matrices[field][candidate_ids][:, qt]
            .toarray()
            .astype(np.float32)
        )

        present = (
            tf > 0
        ).astype(np.float32)

        dl = lengths[field][candidate_ids]

        norm = 1.2 * (
            0.25
            + 0.75 * dl / averages[field]
        )

        weighted = (
            2.2 * tf
            / (tf + norm[:, None] + 1e-8)
        )

        weighted *= weights[None, :]

        scores = weighted @ qp.T

        columns.extend([
            scores.mean(axis=1),
            scores.max(axis=1),
            scores.min(axis=1),
            np.sort(
                scores, axis=1
            )[:, -min(2, len(rr)):].mean(axis=1),
            scores.std(axis=1),
            coverage(present, weights)
        ])

        if field == "full":
            full_present = present

    rare = weights >= rare_threshold
    num = numeric[qt]
    mod = model_term[qt]

    support = (
        full_present
        @ (qp * weights[None, :]).T
    ) / (
        (qp * weights[None, :])
        .sum(axis=1)[None, :]
        + 1e-8
    )

    columns.extend([
        coverage(
            full_present,
            weights * rare
        ),
        coverage(
            full_present,
            weights * num
        ),
        coverage(
            full_present,
            weights * mod
        ),
        coverage(
            full_present,
            weights
            * (review_counts >= 2)
            * review_counts
        ),
        np.full(
            len(candidate_ids),
            float(num.any())
        ),
        np.full(
            len(candidate_ids),
            float(mod.any())
        ),
        support.mean(axis=1),
        support.min(axis=1)
    ])

    X = np.column_stack(
        columns
    ).astype(np.float32)

    assert X.shape == (
        len(candidate_ids), D
    )

    assert np.isfinite(X).all()

    return X

rng = np.random.default_rng(SEED)

train_candidates = []

for i, y in enumerate(train_gold):

    seen = {int(y)}
    hard = []

    for pid in negatives[i]:

        pid = int(pid)

        if pid < 0 or pid in seen:
            continue

        hard.append(pid)
        seen.add(pid)

        if len(hard) >= MAX_NEG:
            break

    if len(hard) < 3:

        train_candidates.append(None)
        continue

    row = np.asarray(
        [int(y)] + hard,
        dtype=np.int32
    )

    rng.shuffle(row)

    train_candidates.append(row)

eligible = np.asarray([
    i for i, row in enumerate(train_candidates)
    if row is not None
])

print("\n===== V172 TRAINING PLAN =====")

print(json.dumps({
    "eligible_queries": int(len(eligible)),
    "feature_count": D,
    "candidate_pairs": int(sum(
        len(train_candidates[i])
        for i in eligible
    ))
}, indent=2))

def build_training_cache():

    path = OUT / "training_features.npz"

    sizes = np.asarray([
        len(train_candidates[i])
        for i in eligible
    ], dtype=np.int32)

    candidate_ids = np.concatenate([
        train_candidates[i]
        for i in eligible
    ])

    y = np.concatenate([
        (
            train_candidates[i]
            == train_gold[i]
        ).astype(np.int32)
        for i in eligible
    ])

    offsets = np.concatenate([
        [0], np.cumsum(sizes)
    ])

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["rows"], eligible
        )

        assert np.array_equal(
            cache["groups"],
            train_indices[eligible]
        )

        assert np.array_equal(
            cache["candidate_ids"],
            candidate_ids
        )

        assert np.array_equal(
            cache["labels"], y
        )

        assert np.array_equal(
            cache["feature_names"],
            np.asarray(feature_names)
        )

        print("Loaded training feature cache.")

        return cache["features"], y, sizes, offsets

    X = np.zeros(
        (len(candidate_ids), D),
        dtype=np.float32
    )

    done = np.zeros(
        len(eligible),
        dtype=bool
    )

    progress_path = OUT / "training_progress.npz"

    if progress_path.exists():

        cache = load(progress_path)

        assert np.array_equal(
            cache["rows"], eligible
        )

        assert np.array_equal(
            cache["groups"],
            train_indices[eligible]
        )

        assert np.array_equal(
            cache["candidate_ids"],
            candidate_ids
        )

        assert np.array_equal(
            cache["feature_names"],
            np.asarray(feature_names)
        )

        X = cache["features"]
        done = cache["done"]

        print(
            "Resumed:",
            int(done.sum())
        )

    def save_progress():

        tmp = OUT / "training_progress.tmp.npz"

        np.savez_compressed(
            tmp,
            rows=eligible,
            groups=train_indices[eligible],
            candidate_ids=candidate_ids,
            feature_names=np.asarray(feature_names),
            features=X,
            done=done
        )

        os.replace(
            tmp, progress_path
        )

    pending = np.flatnonzero(~done)

    for count, j in enumerate(pending, 1):

        i = eligible[j]

        start = offsets[j]
        end = offsets[j + 1]

        X[start:end] = features_for_query(
            train_indices[i],
            train_candidates[i]
        )

        done[j] = True

        if (
            count % 1000 == 0
            or count == len(pending)
        ):

            print(json.dumps({
                "split": "train",
                "completed": int(done.sum()),
                "total": len(eligible),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

            save_progress()

    assert done.all()

    np.savez_compressed(
        path,
        rows=eligible,
        groups=train_indices[eligible],
        candidate_ids=candidate_ids,
        features=X,
        labels=y,
        sizes=sizes,
        feature_names=np.asarray(feature_names)
    )

    return X, y, sizes, offsets

Xtr, ytr, sizes, offsets = (
    build_training_cache()
)

def build_eval_cache(data, split):

    path = OUT / f"{split}_features.npz"

    ids = data["ids"]
    groups = data["global_indices"]

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["ids"], ids
        )

        assert np.array_equal(
            cache["groups"], groups
        )

        assert np.array_equal(
            cache["feature_names"],
            np.asarray(feature_names)
        )

        return cache["features"]

    X = np.zeros(
        (*ids.shape, D),
        dtype=np.float32
    )

    for i, g in enumerate(groups):

        X[i] = features_for_query(
            g, ids[i]
        )

        if (i + 1) % 200 == 0:

            print(
                split,
                i + 1,
                "/",
                len(ids),
                flush=True
            )

    np.savez_compressed(
        path,
        ids=ids,
        groups=groups,
        features=X,
        feature_names=np.asarray(feature_names)
    )

    return X

Xtune = build_eval_cache(tune, "tune")
Xhold = build_eval_cache(hold, "holdout")

def ranks_of(ranked, gold):

    hits = ranked == gold.reshape(-1, 1)

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

def rank_by_score(ids, scores):

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    return np.take_along_axis(
        ids, order, axis=1
    )

tune_reference = rank_by_score(
    tune["ids"],
    tune["combined_oof"]
)

hold_reference = v168["best_ranked"]

final_reference = v171["best_ranked"]

hold_gold = hold["gold"].reshape(-1)

baseline = ranks_of(
    final_reference,
    hold_gold
)

assert np.isclose(
    (baseline <= 10).mean(), 0.740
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
            for k in [
                1, 5, 10, 20,
                30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(gain.sum() - loss.sum())
    }

def zscore(x):

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

def promote(
    ids,
    scores,
    reference,
    alpha,
    protect
):

    ranked = reference.copy()

    for i in range(len(ids)):

        lookup = {
            int(pid): j
            for j, pid in enumerate(ids[i])
        }

        old_positions = {
            int(pid): j
            for j, pid in enumerate(reference[i])
            if int(pid) in lookup
        }

        ordered = [
            int(pid)
            for pid in reference[i]
            if int(pid) in lookup
        ]

        cols = np.asarray([
            lookup[pid]
            for pid in ordered
        ])

        position = np.arange(
            1, len(cols) + 1
        )

        base_score = zscore(
            -np.log(position)[None, :]
        )[0]

        new_score = zscore(
            scores[i, cols][None, :]
        )[0]

        combined = (
            (1 - alpha) * base_score
            + alpha * new_score
        )

        mutable = [
            j for j, pid in enumerate(ordered)
            if old_positions[pid] >= protect
        ]

        if not mutable:
            continue

        mutable = np.asarray(mutable)

        sorted_indices = mutable[
            np.argsort(
                -combined[mutable],
                kind="stable"
            )
        ]

        positions = [
            old_positions[ordered[j]]
            for j in mutable
        ]

        values = [
            ordered[j]
            for j in sorted_indices
        ]

        ranked[i, positions] = values

    return ranked

tune_base_ranks = ranks_of(
    tune_reference,
    tune["gold"]
)

results = []
saved = {}
rank_bank = [baseline]

permutation = np.random.default_rng(
    SEED
).permutation(len(eligible))

for limit in [
    min(3000, len(eligible)),
    len(eligible)
]:

    chosen = permutation[:limit]

    rows = np.concatenate([
        np.arange(
            offsets[i],
            offsets[i + 1]
        )
        for i in chosen
    ])

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=400,
        learning_rate=0.025,
        num_leaves=31,
        max_depth=5,
        min_child_samples=150,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.85,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1
    )

    name = f"train_{limit}"

    print("\n===== TRAINING:", name, "=====")

    print("Groups:", len(chosen))
    print("Samples:", len(rows))
    print("Features:", D)

    model.fit(
        Xtr[rows],
        ytr[rows],
        group=sizes[chosen].tolist()
    )

    model.booster_.save_model(
        str(OUT / f"{name}.txt")
    )

    tune_scores = model.predict(
        Xtune.reshape(-1, D)
    ).reshape(
        Xtune.shape[:2]
    )

    hold_scores = model.predict(
        Xhold.reshape(-1, D)
    ).reshape(
        Xhold.shape[:2]
    )

    assert np.isfinite(tune_scores).all()
    assert np.isfinite(hold_scores).all()

    configs = []

    for alpha in [
        0.0, 0.05, 0.10,
        0.20, 0.30
    ]:

        ranked = promote(
            tune["ids"],
            tune_scores,
            tune_reference,
            alpha,
            5
        )

        ranks = ranks_of(
            ranked,
            tune["gold"]
        )

        result = metrics(
            ranks,
            tune_base_ranks
        )

        configs.append({
            "alpha": alpha,
            **result
        })

    selected = max(
        configs,
        key=lambda x: (
            x["R@10"],
            -x["alpha"]
        )
    )

    alpha = selected["alpha"]

    direct = ranks_of(
        rank_by_score(
            hold["ids"],
            hold_scores
        ),
        hold_gold
    )

    ranked = promote(
        hold["ids"],
        hold_scores,
        final_reference,
        alpha,
        5
    )

    fused = ranks_of(
        ranked,
        hold_gold
    )

    result = {
        "name": name,
        "training_groups": limit,
        "selected_alpha": alpha,
        "tune_selection": selected,
        "holdout_direct": metrics(
            direct, baseline
        ),
        "holdout_fused": metrics(
            fused, baseline
        )
    }

    print(json.dumps(
        result, indent=2
    ))

    results.append(result)

    rank_bank.extend([
        direct,
        fused
    ])

    saved[f"{name}_tune_scores"] = tune_scores
    saved[f"{name}_holdout_scores"] = hold_scores
    saved[f"{name}_direct_ranks"] = direct
    saved[f"{name}_fused_ranks"] = fused
    saved[f"{name}_ranked"] = ranked

old_oracle = v171["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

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

print("\n===== V172 FINAL COMPARISON =====")

for result in results:
    print(json.dumps(result))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold_gold,
    global_indices=hold["global_indices"],
    baseline_ranks=baseline,
    reference_ranked=final_reference,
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
        "baseline": metrics(
            baseline, baseline
        ),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU used: No")
print("Original models not modified.")
print("Development evaluation only.")
