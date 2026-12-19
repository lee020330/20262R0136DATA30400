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
import os
import shutil
import hashlib

import numpy as np
import lightgbm as lgb

from numpy.lib.format import open_memmap

from deploy_v121_v129 import (
    evidence_engine,
    make_features,
    predict_models,
    replay,
    reorder,
    hybrid,
    read,
    sha,
    atomic_json,
    atomic_npz,
    run_lock,
    candidates_ok
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "test_features_v178b"
OUT.mkdir(parents=True, exist_ok=True)

CHUNK = 200
START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

base_path = O / "final_test_v178a/test_base.npz"

base = load(base_path)

test = read(ROOT / "data/test_queries.json")

pids = list(map(
    str,
    read(O / "product_ids.json")
))

catalog = {
    str(row["item_id"]): row
    for row in read(ROOT / "data/catalog.json")
}

query_ids = np.asarray([
    str(row["query_id"])
    for row in test
])

ids = base["ids"]
mask = base["mask"].astype(bool)

ce = base["ce_scores"]
retrieval = base["retrieval_scores"]

expected_combined = base["combined_scores"]

expected_fusion = base[
    "evidence_fusion_scores"
]

feature_names = base["feature_names"]

N, K = ids.shape
D = len(feature_names)

require(N == 19858, "Unexpected query count")
require(K == 100, "Expected 100 candidates")
require(D == 150, "Expected 150 features")

require(mask.all(), "Invalid candidate mask")

require(
    np.array_equal(
        query_ids,
        base["query_ids"].astype(str)
    ),
    "Query alignment mismatch"
)

require(
    len(pids) == len(set(pids))
    == len(catalog) == 50000,
    "Catalog mapping mismatch"
)

require(
    set(pids) == set(catalog),
    "Catalog product IDs mismatch"
)

candidates_ok(
    ids,
    len(pids),
    "V178B test candidates"
)

require(
    np.isfinite(ce).all(),
    "Invalid CE cache"
)

require(
    np.isfinite(retrieval).all(),
    "Invalid retrieval cache"
)

print("===== V178B DATA STATUS =====")

print(json.dumps({
    "test_queries": N,
    "candidate_pairs": N * K,
    "features": D,
    "expected_storage_gib": round(
        N * K * D * 4 / 1024**3,
        3
    ),
    "gpu_used": False
}, indent=2))

sources = {}
source_paths = []

for name, width in [
    ("V71", 300),
    ("V58", 100),
    ("V14", 100)
]:

    path = (
        O / "test_retrieval_v119"
        / f"{name}_test.npz"
    )

    source_paths.append(path)

    data = load(path)

    order = reorder(
        data["query_ids"],
        query_ids,
        name
    )

    predictions = data[
        "predictions"
    ][order]

    require(
        predictions.shape == (N, width),
        f"{name}: shape mismatch"
    )

    candidates_ok(
        predictions,
        len(pids),
        name
    )

    sources[name] = predictions

print("\n===== V178B HYBRID REPLAY =====")

regenerated, regenerated_scores = hybrid(
    sources
)

require(
    np.array_equal(
        regenerated,
        ids
    ),
    "Hybrid candidate order mismatch"
)

require(
    np.allclose(
        regenerated_scores,
        retrieval,
        rtol=0,
        atol=1e-8
    ),
    "Hybrid retrieval score mismatch"
)

del regenerated
del regenerated_scores

print("Hybrid candidate and score replay passed.")

model_paths = {
    name: (
        O / "independent_evidence_v121d2"
        / f"{name}_ranker.txt"
    )
    for name in [
        "combined",
        "evidence_only"
    ]
}

models = {
    name: lgb.Booster(
        model_file=str(path)
    )
    for name, path in model_paths.items()
}

require(
    models["combined"].num_feature() == 150,
    "Combined feature count mismatch"
)

require(
    models["evidence_only"].num_feature() == 92,
    "Evidence feature count mismatch"
)

print("\n===== V178B EVIDENCE ENGINE =====")

engine, ev_names = evidence_engine(
    pids,
    catalog
)

require(
    len(ev_names) == 46,
    "Evidence feature count mismatch"
)

print("\n===== V178B HOLDOUT REPLAY =====")

held, train, chosen, held_names = replay(
    ROOT,
    pids,
    catalog,
    engine,
    ev_names,
    models
)

require(
    held_names == feature_names.tolist(),
    "Holdout/test feature schema mismatch"
)

del held
del train
del chosen

def build_features(rows):

    F, names = make_features(
        [test[int(i)] for i in rows],
        ids[rows],
        ce[rows],
        retrieval[rows],
        {
            name: value[rows]
            for name, value in sources.items()
        },
        engine,
        ev_names
    )

    require(
        names == feature_names.tolist(),
        "Generated feature order mismatch"
    )

    require(
        F.shape == (len(rows), K, D),
        "Generated feature shape mismatch"
    )

    require(
        np.isfinite(F).all(),
        "Nonfinite generated features"
    )

    return F

def verify_scores(F, rows):

    combined, evidence, fusion = predict_models(
        models,
        F,
        ce[rows]
    )

    combined_error = float(
        np.max(np.abs(
            combined
            - expected_combined[rows]
        ))
    )

    fusion_error = float(
        np.max(np.abs(
            fusion
            - expected_fusion[rows]
        ))
    )

    require(
        np.allclose(
            combined,
            expected_combined[rows],
            rtol=1e-7,
            atol=1e-7
        ),
        f"Combined replay mismatch: {combined_error}"
    )

    require(
        np.allclose(
            fusion,
            expected_fusion[rows],
            rtol=1e-7,
            atol=1e-7
        ),
        f"Evidence fusion replay mismatch: {fusion_error}"
    )

    order = np.argsort(
        -combined,
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        ids[rows],
        order,
        axis=1
    )

    require(
        np.array_equal(
            ranked[:, :10],
            base["combined_ranked"][rows, :10]
        ),
        "Combined Top-10 replay mismatch"
    )

    fusion_order = np.argsort(
        -fusion,
        axis=1,
        kind="stable"
    )

    fusion_ranked = np.take_along_axis(
        ids[rows],
        fusion_order,
        axis=1
    )

    require(
        np.array_equal(
            fusion_ranked[:, :10],
            base["evidence_ranked"][rows, :10]
        ),
        "Evidence Top-10 replay mismatch"
    )

    return (
        combined.astype(np.float32),
        evidence.astype(np.float32),
        fusion.astype(np.float32),
        combined_error,
        fusion_error
    )

print("\n===== V178B TEST SMOKE =====")

smoke_rows = np.unique(
    np.linspace(
        0,
        N - 1,
        16,
        dtype=np.int32
    )
)

smoke_features = build_features(
    smoke_rows
)

_, _, _, ce_error, fe_error = verify_scores(
    smoke_features,
    smoke_rows
)

print(json.dumps({
    "queries": len(smoke_rows),
    "candidate_pairs": len(smoke_rows) * K,
    "features": D,
    "combined_max_error": ce_error,
    "fusion_max_error": fe_error,
    "top10_replay_passed": True
}, indent=2))

del smoke_features

feature_path = OUT / "test_features.npy"

progress_path = OUT / "progress.npz"

manifest_path = OUT / "manifest.json"

hash_paths = [
    Path(__file__),
    ROOT / "deploy_v121_v129.py",
    ROOT / "data/test_queries.json",
    ROOT / "data/catalog.json",
    O / "product_ids.json",
    base_path,
    *source_paths,
    *model_paths.values()
]

manifest = {
    "shape": [N, K, D],
    "dtype": "float32",
    "feature_names": feature_names.tolist(),
    "inputs": {
        str(path.relative_to(ROOT)): sha(path)
        for path in hash_paths
    }
}

fingerprint = hashlib.sha256(
    json.dumps(
        manifest,
        sort_keys=True
    ).encode()
).hexdigest()

manifest["fingerprint"] = fingerprint

with run_lock(OUT):

    if manifest_path.exists():

        old_manifest = read(manifest_path)

        require(
            old_manifest == manifest,
            "Input fingerprint changed. "
            "Use a new output directory."
        )

    else:

        require(
            not feature_path.exists()
            and not progress_path.exists(),
            "Existing cache has no manifest"
        )

        atomic_json(
            manifest_path,
            manifest
        )

    if feature_path.exists():

        F_all = open_memmap(
            feature_path,
            mode="r+"
        )

        require(
            F_all.shape == (N, K, D),
            "Existing feature cache shape mismatch"
        )

        require(
            F_all.dtype == np.float32,
            "Existing feature cache dtype mismatch"
        )

    else:

        require(
            not progress_path.exists(),
            "Progress exists but feature cache is missing"
        )

        free = shutil.disk_usage(
            OUT
        ).free

        required = (
            N * K * D * 4
            + 256 * 1024**2
        )

        require(
            free >= required,
            "Insufficient free disk space"
        )

        F_all = open_memmap(
            feature_path,
            mode="w+",
            dtype=np.float32,
            shape=(N, K, D)
        )

    done = np.zeros(
        N,
        dtype=bool
    )

    combined_scores = np.full(
        (N, K),
        np.nan,
        dtype=np.float32
    )

    evidence_scores = np.full(
        (N, K),
        np.nan,
        dtype=np.float32
    )

    fusion_scores = np.full(
        (N, K),
        np.nan,
        dtype=np.float32
    )

    if progress_path.exists():

        cache = load(progress_path)

        require(
            str(cache["fingerprint"].item())
            == fingerprint,
            "Progress fingerprint mismatch"
        )

        require(
            np.array_equal(
                cache["query_ids"],
                query_ids
            ),
            "Progress query mismatch"
        )

        require(
            np.array_equal(
                cache["ids"],
                ids
            ),
            "Progress candidate mismatch"
        )

        done = cache["done"]

        combined_scores = cache[
            "combined_scores"
        ]

        evidence_scores = cache[
            "evidence_only_scores"
        ]

        fusion_scores = cache[
            "evidence_fusion_scores"
        ]

        require(
            done.shape == (N,)
            and done.dtype == np.bool_,
            "Invalid progress flags"
        )

        for values in [
            combined_scores,
            evidence_scores,
            fusion_scores
        ]:

            require(
                values.shape == (N, K),
                "Invalid progress score shape"
            )

            require(
                np.isfinite(values[done]).all(),
                "Invalid completed score"
            )

        completed = np.flatnonzero(done)

        if len(completed):

            probe_rows = completed[
                np.unique(np.linspace(
                    0,
                    len(completed) - 1,
                    min(16, len(completed)),
                    dtype=int
                ))
            ]

            c, e, f, _, _ = verify_scores(
                np.asarray(F_all[probe_rows]),
                probe_rows
            )

            require(
                np.allclose(
                    e,
                    evidence_scores[probe_rows],
                    rtol=1e-7,
                    atol=1e-7
                ),
                "Resume evidence replay failed"
            )

        print("Resumed:", int(done.sum()))

    print("\n===== V178B FULL FEATURE BUILD =====")

    for start in range(
        0, N, CHUNK
    ):

        end = min(
            start + CHUNK,
            N
        )

        rows = np.arange(
            start,
            end
        )

        rows = rows[~done[rows]]

        if not len(rows):
            continue

        F = build_features(rows)

        c, e, f, c_err, f_err = (
            verify_scores(F, rows)
        )

        F_all[rows] = F

        F_all.flush()

        combined_scores[rows] = c

        evidence_scores[rows] = e

        fusion_scores[rows] = f

        done[rows] = True

        atomic_npz(
            progress_path,
            fingerprint=np.asarray(
                fingerprint
            ),
            query_ids=query_ids,
            ids=ids,
            done=done,
            combined_scores=combined_scores,
            evidence_only_scores=evidence_scores,
            evidence_fusion_scores=fusion_scores
        )

        print(json.dumps({
            "completed": int(done.sum()),
            "total": N,
            "percentage": round(
                100 * done.mean(),
                2
            ),
            "combined_max_error": c_err,
            "fusion_max_error": f_err,
            "elapsed_seconds": round(
                time.perf_counter() - START,
                2
            )
        }), flush=True)

        del F
        del c, e, f

    require(
        done.all(),
        "Incomplete feature cache"
    )

    print("\n===== V178B FINAL FEATURE AUDIT =====")

    for start in range(
        0, N, CHUNK
    ):

        end = min(
            start + CHUNK,
            N
        )

        require(
            np.isfinite(
                F_all[start:end]
            ).all(),
            "Invalid final feature cache"
        )

    require(
        np.allclose(
            combined_scores,
            expected_combined,
            rtol=1e-7,
            atol=1e-7
        ),
        "Final combined replay failed"
    )

    require(
        np.allclose(
            fusion_scores,
            expected_fusion,
            rtol=1e-7,
            atol=1e-7
        ),
        "Final evidence replay failed"
    )

    atomic_npz(
        OUT / "test_metadata.npz",
        query_ids=query_ids,
        ids=ids,
        mask=mask,
        ce=ce,
        retrieval=retrieval,
        combined_scores=expected_combined,
        evidence_only_scores=evidence_scores,
        evidence_fusion_scores=expected_fusion,
        feature_names=feature_names,
        fingerprint=np.asarray(
            fingerprint
        )
    )

    report = {
        "queries": N,
        "candidate_pairs": N * K,
        "feature_shape": [N, K, D],
        "feature_dtype": "float32",
        "feature_file_gib": round(
            feature_path.stat().st_size
            / 1024**3,
            3
        ),
        "completed_queries": int(done.sum()),
        "combined_replay_passed": True,
        "evidence_replay_passed": True,
        "gpu_used": False,
        "new_ce_inference": False,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        ),
        "feature_path": str(feature_path)
    }

    atomic_json(
        OUT / "summary.json",
        report
    )

    print("\n===== V178B FINAL STATUS =====")

    print(json.dumps(
        report,
        indent=2
    ))

    del F_all

print("\nSaved:", OUT)
print("GPU used: No")
print("New model training: No")
print("No submission generated.")
