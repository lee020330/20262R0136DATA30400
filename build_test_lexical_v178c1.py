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
import ast
import json
import re
import html
import time

import numpy as np
import joblib
import lightgbm as lgb

from deploy_v121_v129 import (
    atomic_npz,
    atomic_json,
    run_lock,
    sha
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "test_lexical_v178c1"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
CHUNK = 500

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

SOURCE = ROOT / "train_large_scale_lexical_v172.py"

INDEX_PATH = (
    O / "attribute_bm25_v164/bm25_index.joblib"
)

META_PATH = (
    O / "test_features_v178b/test_metadata.npz"
)

MODEL_PATHS = {
    name: (
        O / "large_scale_lexical_v172"
        / f"{name}.txt"
    )
    for name in [
        "train_3000",
        "train_18000"
    ]
}

meta = load(META_PATH)

test = read(ROOT / "data/test_queries.json")

train = read(ROOT / "data/train_gold.json")

pids = read(O / "product_ids.json")

ids = meta["ids"]

query_ids = np.asarray([
    str(row["query_id"])
    for row in test
])

N, K = ids.shape

require(N == 19858, "Query count mismatch")
require(K == 100, "Candidate count mismatch")
require(meta["mask"].all(), "Invalid mask")

require(
    np.array_equal(
        query_ids,
        meta["query_ids"].astype(str)
    ),
    "Query order mismatch"
)

require(
    np.issubdtype(ids.dtype, np.integer),
    "Noninteger candidate IDs"
)

require(
    ((ids >= 0) & (ids < len(pids))).all(),
    "Invalid product IDs"
)

require(
    (
        np.diff(
            np.sort(ids, axis=1),
            axis=1
        ) > 0
    ).all(),
    "Duplicate product IDs"
)

index = joblib.load(INDEX_PATH)

require(
    list(index["product_ids"]) == pids,
    "BM25 catalog mapping mismatch"
)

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

require(D == 32, "Feature count mismatch")

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

wanted = {
    "text",
    "normalize",
    "coverage",
    "features_for_query"
}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in wanted
]

require(
    {node.name for node in nodes} == wanted,
    "V172 feature functions not found"
)

module = ast.Module(
    body=nodes,
    type_ignores=[]
)

ast.fix_missing_locations(module)

namespace = {
    "np": np,
    "re": re,
    "html": html,
    "vectorizer": vectorizer,
    "matrices": matrices,
    "lengths": lengths,
    "averages": averages,
    "idf": idf,
    "fields": fields,
    "numeric": numeric,
    "model_term": model_term,
    "rare_threshold": rare_threshold,
    "D": D
}

exec(
    compile(
        module,
        str(SOURCE),
        "exec"
    ),
    namespace
)

text = namespace["text"]

normalize = namespace["normalize"]

features_for_query = namespace[
    "features_for_query"
]

def make_reviews(rows):

    def reviews(g):

        values = [
            normalize(r.get("text", ""))
            for r in rows[int(g)]["reviews"]
            if isinstance(r, dict)
        ]

        return [
            v for v in values if v
        ][:5] or [""]

    return reviews

models = {
    name: lgb.Booster(
        model_file=str(path)
    )
    for name, path in MODEL_PATHS.items()
}

for name, model in models.items():

    require(
        model.num_feature() == D,
        f"{name}: dimension mismatch"
    )

def predict(F):

    return {
        name: model.predict(
            F.reshape(-1, D),
            num_threads=4
        ).reshape(F.shape[:2])

        for name, model in models.items()
    }

print("===== V178C1 DATA STATUS =====")

print(json.dumps({
    "test_queries": N,
    "candidate_pairs": N * K,
    "features": D,
    "models": list(models),
    "gpu_used": False
}, indent=2))

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

held_features = load(
    O / "large_scale_lexical_v172/holdout_features.npz"
)

held_scores = load(
    O / "large_scale_lexical_v172/results.npz"
)

require(
    np.array_equal(
        held_features["ids"],
        hold["ids"]
    ),
    "Holdout candidate mismatch"
)

require(
    np.array_equal(
        held_scores["ids"],
        hold["ids"]
    ),
    "Holdout score candidate mismatch"
)

require(
    np.array_equal(
        held_features["groups"].reshape(-1),
        hold["global_indices"].reshape(-1)
    ),
    "Holdout query mismatch"
)

require(
    np.array_equal(
        held_scores["global_indices"].reshape(-1),
        hold["global_indices"].reshape(-1)
    ),
    "Holdout score query mismatch"
)

require(
    np.array_equal(
        held_features["feature_names"],
        np.asarray(feature_names)
    ),
    "Holdout feature schema mismatch"
)

namespace["reviews"] = make_reviews(train)

probe = np.unique(
    np.linspace(
        0,
        len(hold["ids"]) - 1,
        32,
        dtype=int
    )
)

F = np.stack([
    features_for_query(
        int(hold["global_indices"][i]),
        hold["ids"][i]
    )
    for i in probe
])

expected = held_features[
    "features"
][probe]

feature_error = float(
    np.max(np.abs(F - expected))
)

print("\n===== V178C1 HOLDOUT REPLAY =====")

print(json.dumps({
    "queries": len(probe),
    "pairs": len(probe) * K,
    "feature_max_error": feature_error
}))

require(
    np.allclose(
        F,
        expected,
        rtol=2e-5,
        atol=2e-5
    ),
    "V172 feature replay failed"
)

replayed = predict(F)

for name, scores in replayed.items():

    expected = held_scores[
        f"{name}_holdout_scores"
    ][probe]

    error = float(
        np.max(
            np.abs(scores - expected)
        )
    )

    print(json.dumps({
        "model": name,
        "score_max_error": error
    }))

    require(
        np.allclose(
            scores,
            expected,
            rtol=1e-7,
            atol=1e-7
        ),
        f"{name}: score replay failed"
    )

del F
del hold
del held_features
del held_scores
del train

namespace["reviews"] = make_reviews(test)

print("\n===== V178C1 TEST SMOKE =====")

smoke = np.stack([
    features_for_query(i, ids[i])
    for i in range(16)
])

require(
    smoke.shape == (16, K, D),
    "Smoke feature shape mismatch"
)

require(
    np.isfinite(smoke).all(),
    "Nonfinite smoke features"
)

smoke_scores = predict(smoke)

for name, scores in smoke_scores.items():

    require(
        np.isfinite(scores).all(),
        "Nonfinite smoke scores"
    )

    print(json.dumps({
        "model": name,
        "shape": list(scores.shape),
        "score_min": float(scores.min()),
        "score_max": float(scores.max())
    }))

del smoke

hash_paths = [
    Path(__file__).resolve(),
    SOURCE,
    ROOT / "data/test_queries.json",
    O / "product_ids.json",
    INDEX_PATH,
    META_PATH,
    *MODEL_PATHS.values()
]

manifest = {
    "queries": N,
    "candidate_width": K,
    "feature_names": feature_names,
    "inputs": {
        str(path.relative_to(ROOT)): sha(path)
        for path in hash_paths
    }
}

progress_path = OUT / "progress.npz"

manifest_path = OUT / "manifest.json"

with run_lock(OUT):

    if manifest_path.exists():

        require(
            read(manifest_path) == manifest,
            "Input manifest changed"
        )

    else:

        require(
            not progress_path.exists(),
            "Progress without manifest"
        )

        atomic_json(
            manifest_path,
            manifest
        )

    done = np.zeros(
        N,
        dtype=bool
    )

    scores = {
        name: np.full(
            (N, K),
            np.nan,
            dtype=np.float32
        )
        for name in models
    }

    if progress_path.exists():

        progress = load(progress_path)

        require(
            np.array_equal(
                progress["query_ids"],
                query_ids
            ),
            "Resume query mismatch"
        )

        require(
            np.array_equal(
                progress["ids"],
                ids
            ),
            "Resume candidate mismatch"
        )

        done = progress["done"]

        require(
            done.shape == (N,)
            and done.dtype == np.bool_,
            "Invalid completion flags"
        )

        for name in models:

            scores[name] = progress[
                f"{name}_scores"
            ]

            require(
                scores[name].shape == (N, K),
                "Resume score shape mismatch"
            )

            require(
                np.isfinite(
                    scores[name][done]
                ).all(),
                "Invalid completed scores"
            )

        print("Resumed:", int(done.sum()))

    print("\n===== V178C1 FULL TEST =====")

    for start in range(0, N, CHUNK):

        end = min(start + CHUNK, N)

        rows = np.arange(start, end)

        rows = rows[~done[rows]]

        if not len(rows):
            continue

        F = np.stack([
            features_for_query(
                int(i), ids[i]
            )
            for i in rows
        ])

        require(
            F.shape == (len(rows), K, D),
            "Feature shape mismatch"
        )

        require(
            np.isfinite(F).all(),
            "Nonfinite lexical features"
        )

        predicted = predict(F)

        for name, values in predicted.items():

            require(
                np.isfinite(values).all(),
                "Nonfinite lexical predictions"
            )

            scores[name][rows] = values

        done[rows] = True

        atomic_npz(
            progress_path,
            query_ids=query_ids,
            ids=ids,
            done=done,
            **{
                f"{name}_scores": values
                for name, values in scores.items()
            }
        )

        print(json.dumps({
            "completed": int(done.sum()),
            "total": N,
            "percentage": round(
                done.mean() * 100,
                2
            ),
            "elapsed_seconds": round(
                time.perf_counter() - START,
                2
            )
        }), flush=True)

        del F
        del predicted

    require(
        done.all(),
        "Incomplete test inference"
    )

    for name, values in scores.items():

        require(
            np.isfinite(values).all(),
            f"{name}: incomplete final scores"
        )

    def zscore(x):

        return (
            x - x.mean(
                axis=1,
                keepdims=True
            )
        ) / (
            x.std(
                axis=1,
                keepdims=True
            ) + 1e-8
        )

    def logrank(x):

        order = np.argsort(
            -x,
            axis=1,
            kind="stable"
        )

        rank = np.argsort(
            order,
            axis=1,
            kind="stable"
        ) + 1

        return -np.log(
            rank.astype(np.float32)
        )

    atomic_npz(
        OUT / "test_scores.npz",
        query_ids=query_ids,
        ids=ids,
        mask=meta["mask"],
        train_3000_scores=scores["train_3000"],
        train_18000_scores=scores["train_18000"]
    )

    print("\n===== V178C1 FINAL AUDIT =====")

    for name, values in scores.items():

        print(json.dumps({
            "model": name,
            "shape": list(values.shape),
            "finite_fraction": float(
                np.isfinite(values).mean()
            ),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max())
        }))

    correlation = float(
        np.corrcoef(
            scores["train_3000"].ravel(),
            scores["train_18000"].ravel()
        )[0, 1]
    )

    report = {
        "queries": N,
        "candidate_pairs": N * K,
        "completed_queries": int(done.sum()),
        "models": list(models),
        "holdout_replay_passed": True,
        "test_smoke_passed": True,
        "model_score_correlation": correlation,
        "gpu_used": False,
        "new_training": False,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        )
    }

    atomic_json(
        OUT / "summary.json",
        report
    )

    print("\n===== V178C1 FINAL STATUS =====")

    print(json.dumps(
        report,
        indent=2
    ))

print("\nSaved:", OUT)
print("GPU used: No")
print("New model training: No")
print("No submission generated.")
