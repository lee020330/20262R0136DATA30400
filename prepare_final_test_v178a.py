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

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "final_test_v178a"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

test = read(ROOT / "data/test_queries.json")
pids = read(O / "product_ids.json")

query_ids = np.asarray([
    str(row["query_id"]) for row in test
])

N = len(query_ids)

assert N == 19858
assert len(np.unique(query_ids)) == N
assert len(pids) == 50000

def align_queries(data):

    source_ids = np.asarray([
        str(x) for x in data["query_ids"]
    ])

    assert len(source_ids) == N
    assert len(np.unique(source_ids)) == N

    lookup = {
        qid: i
        for i, qid in enumerate(source_ids)
    }

    assert set(lookup) == set(query_ids)

    order = np.asarray([
        lookup[qid] for qid in query_ids
    ])

    result = {}

    for key, value in data.items():

        if (
            key != "feature_names"
            and value.ndim >= 1
            and value.shape[0] == N
        ):

            result[key] = value[order]

        else:

            result[key] = value

    return result

deploy_path = (
    O / "deploy_v121_v129"
    / "994d9ed1e1c7830f097f"
    / "test_results.npz"
)

deploy = align_queries(
    load(deploy_path)
)

hybrid = align_queries(
    load(
        O / "independent_hybrid_v119/test_top300.npz"
    )
)

ids = deploy["ids"]
mask = deploy["mask"].astype(bool)

assert ids.shape == (N, 100)
assert mask.shape == ids.shape

assert (
    (ids[mask] >= 0)
    & (ids[mask] < len(pids))
).all()

assert mask.sum(axis=1).min() >= 10

for i in range(N):

    row = ids[i, mask[i]]

    assert len(row) == len(np.unique(row))

score_keys = [
    "ce_scores",
    "retrieval_scores",
    "combined_scores",
    "evidence_fusion_scores"
]

print("===== V178A TEST SCORE VERIFICATION =====")

for key in score_keys:

    values = deploy[key]

    assert values.shape == ids.shape
    assert np.isfinite(values[mask]).all()

    valid_scores = values[mask]

    print(json.dumps({
        "source": key,
        "shape": list(values.shape),
        "valid_pairs": int(mask.sum()),
        "min": float(valid_scores.min()),
        "max": float(valid_scores.max()),
        "mean": float(valid_scores.mean()),
        "std": float(valid_scores.std())
    }))

def rank_scores(scores):

    order = np.argsort(
        -np.where(mask, scores, -np.inf),
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    ranked_mask = np.take_along_axis(
        mask, order, axis=1
    )

    return np.where(
        ranked_mask, ranked, -1
    )

combined_ranked = rank_scores(
    deploy["combined_scores"]
)

evidence_ranked = rank_scores(
    deploy["evidence_fusion_scores"]
)

print("\n===== V178A PREDICTION REPLAY =====")

replay_report = {}

for name, ranked, key in [
    (
        "combined",
        combined_ranked,
        "combined_predictions"
    ),
    (
        "evidence",
        evidence_ranked,
        "evidence_fusion_predictions"
    )
]:

    cached = deploy[key]

    assert cached.shape == (N, 10)

    exact = (
        ranked[:, :10] == cached
    ).all(axis=1)

    set_match = np.asarray([
        set(ranked[i, :10])
        == set(cached[i])
        for i in range(N)
    ])

    report = {
        "model": name,
        "exact_order_match": float(
            exact.mean()
        ),
        "top10_set_match": float(
            set_match.mean()
        ),
        "different_query_count": int(
            (~set_match).sum()
        )
    }

    replay_report[name] = report

    print(json.dumps(report))

hybrid_ids = hybrid["ids"]
hybrid_mask = hybrid["mask"].astype(bool)

assert hybrid_ids.shape == (N, 300)

assert (
    (hybrid_ids[hybrid_mask] >= 0)
    & (hybrid_ids[hybrid_mask] < len(pids))
).all()

print("\n===== V178A CANDIDATE ALIGNMENT =====")

overlap_counts = []

for i in range(N):

    a = set(
        ids[i, mask[i]].tolist()
    )

    b = set(
        hybrid_ids[i, hybrid_mask[i]].tolist()
    )

    overlap_counts.append(len(a & b))

overlap_counts = np.asarray(
    overlap_counts
)

print(json.dumps({
    "mean_top100_top300_overlap": float(
        overlap_counts.mean()
    ),
    "min_overlap": int(
        overlap_counts.min()
    ),
    "all_top100_preserved_queries": int(
        (
            overlap_counts
            == mask.sum(axis=1)
        ).sum()
    )
}, indent=2))

retrieval_sources = {}

for name in ["V14", "V58", "V71"]:

    path = (
        O / "test_retrieval_v119"
        / f"{name}_test.npz"
    )

    data = align_queries(
        load(path)
    )

    pred = data["predictions"]

    assert pred.shape[0] == N

    assert np.issubdtype(
        pred.dtype, np.integer
    )

    assert (
        (pred >= -1)
        & (pred < len(pids))
    ).all()

    retrieval_sources[name] = pred

print("\n===== V178A RETRIEVAL FEATURES =====")

source_ranks = np.full(
    (N, 100, 3),
    100000,
    dtype=np.int32
)

for j, (name, predictions) in enumerate(
    retrieval_sources.items()
):

    for i in range(N):

        lookup = {}

        for pos, pid in enumerate(
            predictions[i], 1
        ):

            if pid >= 0:
                lookup.setdefault(
                    int(pid), pos
                )

        for col, pid in enumerate(ids[i]):

            if mask[i, col]:

                source_ranks[i, col, j] = (
                    lookup.get(
                        int(pid), 100000
                    )
                )

    covered = (
        (source_ranks[:, :, j] < 100000)
        & mask
    )

    print(json.dumps({
        "source": name,
        "retrieval_width": int(
            predictions.shape[1]
        ),
        "candidate_coverage": float(
            covered.sum() / mask.sum()
        )
    }))

print("\n===== V178A FEATURE SCHEMA =====")

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

names = deploy["feature_names"]

assert np.array_equal(
    names, hold["feature_names"]
)

print("Feature schema matched:", len(names))

for j, name in enumerate(names):
    print(j, str(name))

print("\n===== V178A IMPLEMENTATION INVENTORY =====")

keywords = [
    "combined_scores",
    "feature_names",
    "evidence_fusion_scores",
    "test_results.npz",
    "combined_oof",
    "full_stacking",
    "product_embeddings.npz"
]

implementation_report = []

for path in ROOT.rglob("*.py"):

    rel = path.relative_to(ROOT)

    if any(
        part.startswith(".")
        or part in [
            "site-packages",
            "__pycache__",
            "outputs"
        ]
        for part in rel.parts
    ):
        continue

    try:

        source = path.read_text(
            encoding="utf-8-sig"
        )

    except Exception:

        continue

    matches = [
        key for key in keywords
        if key in source
    ]

    if len(matches) < 2:
        continue

    report = {
        "path": str(rel),
        "matched": matches,
        "lines": len(
            source.splitlines()
        )
    }

    implementation_report.append(report)

implementation_report.sort(
    key=lambda x: len(x["matched"]),
    reverse=True
)

for report in implementation_report[:40]:
    print(json.dumps(report))

print("\n===== V178A MODEL INVENTORY =====")

model_report = []

folders = [
    "independent_evidence_v121d2",
    "independent_evidence_v121e2",
    "deploy_v121_v129",
    "contrastive_rerank_v142",
    "residual_late_interaction_v154",
    "boundary_late_interaction_v155",
    "list_aware_reranker_v162",
    "multiview_dense_v163",
    "attribute_bm25_v164",
    "residual_dense_v165",
    "expanded_ce_recovery_v170",
    "large_scale_lexical_v172",
    "large_scale_dense_v173",
    "supervised_stacking_v176"
]

for folder in folders:

    directory = O / folder

    found = []

    if directory.exists():

        for path in directory.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower() in [
                    ".pt",
                    ".pth",
                    ".txt",
                    ".joblib",
                    ".pkl",
                    ".safetensors"
                ]
            ):

                found.append(
                    str(path.relative_to(O))
                )

    report = {
        "folder": folder,
        "model_count": len(found),
        "models": found
    }

    model_report.append(report)

    print(json.dumps(report))

np.savez_compressed(
    OUT / "test_base.npz",
    query_ids=query_ids,
    ids=ids,
    mask=mask,
    ce_scores=deploy["ce_scores"],
    retrieval_scores=deploy["retrieval_scores"],
    combined_scores=deploy["combined_scores"],
    evidence_fusion_scores=deploy[
        "evidence_fusion_scores"
    ],
    combined_ranked=combined_ranked,
    evidence_ranked=evidence_ranked,
    hybrid_ids=hybrid_ids,
    hybrid_mask=hybrid_mask,
    source_ranks=source_ranks,
    source_names=np.asarray([
        "V14", "V58", "V71"
    ]),
    feature_names=names
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "test_queries": N,
        "prediction_replay": replay_report,
        "implementation_inventory":
            implementation_report,
        "model_inventory": model_report
    }, f, indent=2)

print("\n===== V178A FINAL STATUS =====")

print(json.dumps({
    "test_queries": N,
    "top100_valid_pairs": int(mask.sum()),
    "feature_schema_matched": True,
    "combined_replay": replay_report["combined"],
    "evidence_replay": replay_report["evidence"],
    "implementation_files_found": len(
        implementation_report
    ),
    "gpu_used": False
}, indent=2))

print("\nSaved:", OUT)
print("No original files modified.")
print("No submission generated.")
