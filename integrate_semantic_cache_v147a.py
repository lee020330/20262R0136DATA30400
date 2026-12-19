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
OUT = O / "semantic_cache_v147a"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(
    O / "independent_evidence_v121e2/fixed_holdout.npz",
    allow_pickle=True
) as d:
    ids = d["ids"].copy()
    gold = d["gold"].reshape(-1).copy()
    groups = d["global_indices"].reshape(-1).copy()
    mask = d["mask"].astype(bool)
    base = d["combined_scores"].copy()
    base_ce = d["ce"].copy()

with np.load(
    O / "full_corpus_prf_v145/results.npz",
    allow_pickle=True
) as d:
    assert np.array_equal(ids, d["ids"])
    assert np.array_equal(gold, d["gold"])
    assert np.array_equal(groups, d["global_indices"])
    assert np.array_equal(mask, d["mask"])

    anchor = d["pred_anchored_prf"].copy()
    anchor_scores = d["score_anchored_prf"].copy()
    base_order = d["v142_order"].copy()

assert mask.all()

n, old_k = ids.shape
WIDTH = 500

base_ids = np.take_along_axis(
    ids, base_order, axis=1
)

def union(a, b):
    result = list(dict.fromkeys(
        int(x)
        for x in np.concatenate([a, b])
        if 0 <= int(x) < 50000
    ))

    if len(result) < WIDTH:
        raise ValueError(
            "Insufficient candidates"
        )

    return result[:WIDTH]

candidates = np.asarray([
    union(base_ids[i], anchor[i])
    for i in range(n)
], dtype=np.int32)

assert np.array_equal(
    candidates[:, :old_k],
    base_ids
)

candidate_lookup = [
    {
        int(item): j
        for j, item in enumerate(row)
    }
    for row in candidates
]

old_hit = (
    ids == gold[:, None]
).any(axis=1)

expanded_hit = (
    candidates == gold[:, None]
).any(axis=1)

print("===== V147A CANDIDATE STATUS =====")
print("Queries:", n)
print("Candidates:", candidates.shape)
print("Original recall:", old_hit.mean())
print("Expanded recall:", expanded_hit.mean())

print(
    "New gold candidates:",
    int((expanded_hit & ~old_hit).sum())
)

features = {}
summaries = {}

def report(name, matrix):

    valid = np.isfinite(matrix)
    new_valid = valid[:, old_k:]

    gold_covered = (
        valid
        & (candidates == gold[:, None])
    ).any(axis=1)

    result = {
        "valid_pairs": int(valid.sum()),
        "mean_available_per_query": float(
            valid.sum(axis=1).mean()
        ),
        "new_candidate_pairs": int(
            new_valid.sum()
        ),
        "mean_new_per_query": float(
            new_valid.sum(axis=1).mean()
        ),
        "gold_covered": int(
            gold_covered.sum()
        ),
        "new_gold_covered": int(
            (gold_covered & ~old_hit).sum()
        )
    }

    summaries[name] = result

    print(
        name,
        json.dumps(result)
    )

def align(source_ids, scores, source_rows, valid):

    result = np.full(
        (n, WIDTH),
        np.nan,
        dtype=np.float32
    )

    for i, j in source_rows:

        lookup = candidate_lookup[i]

        for p in np.flatnonzero(valid[j]):

            item = int(source_ids[j, p])
            target = lookup.get(item)

            if target is not None:
                result[i, target] = scores[j, p]

    return result

def load_source(
    name,
    path,
    id_key,
    score_key=None,
    ranked=False,
    ce=False
):

    print("\n===== SOURCE:", name, "=====")

    if not path.exists():
        print("MISSING:", path)
        return

    with np.load(path, allow_pickle=True) as d:

        required = [
            "global_indices",
            "gold",
            id_key
        ]

        if not all(x in d.files for x in required):
            print("SKIPPED: mapping unavailable")
            return

        sg = d["global_indices"].reshape(-1)
        sy = d["gold"].reshape(-1)
        si = d[id_key]

        assert si.ndim == 2
        assert si.shape[0] == len(sg)
        assert len(sg) == len(sy)
        assert len(np.unique(sg)) == len(sg)

        mapping = {
            int(g): j
            for j, g in enumerate(sg)
        }

        rows = [
            (i, mapping[int(g)])
            for i, g in enumerate(groups)
            if int(g) in mapping
        ]

        print("Matched queries:", len(rows))

        if not rows:
            return

        for i, j in rows:
            assert gold[i] == sy[j], (
                name,
                "Gold mismatch",
                i,
                j
            )

        valid = (
            (si >= 0) & (si < 50000)
        )

        if "mask" in d.files:
            source_mask = d["mask"]

            if source_mask.shape == si.shape:
                valid &= source_mask.astype(bool)

        if ranked:

            rr = np.broadcast_to(
                1.0 / (
                    60 + np.arange(
                        1, si.shape[1] + 1
                    )
                ),
                si.shape
            )

            matrix = align(
                si, rr, rows, valid
            )

            key = name + "_rrf"

            features[key] = matrix
            report(key, matrix)

        if score_key is not None:

            if score_key not in d.files:
                print("Score key unavailable:", score_key)
                return

            score = d[score_key]

            assert score.shape == si.shape

            score_valid = (
                valid & np.isfinite(score)
            )

            if ce:

                if "cached" not in d.files or "pending" not in d.files:
                    print("SKIPPED: CE validity unknown")
                    return

                cached = d["cached"].astype(bool)
                pending = d["pending"].astype(bool)

                assert cached.shape == si.shape
                assert pending.shape == si.shape

                score_valid &= cached & ~pending

                print(
                    "Valid cached CE:",
                    int(score_valid.sum())
                )

                print(
                    "Pending CE:",
                    int((valid & pending).sum())
                )

            matrix = align(
                si, score, rows, score_valid
            )

            key = name + "_score"

            features[key] = matrix
            report(key, matrix)

print("\n===== ORIGINAL CE =====")

original_ce = align(
    ids,
    base_ce,
    [(i, i) for i in range(n)],
    mask & np.isfinite(base_ce)
)

features["original_ce"] = original_ce
report("original_ce", original_ce)

print("\n===== ANCHORED PRF =====")

anchor_matrix = align(
    anchor,
    anchor_scores,
    [(i, i) for i in range(n)],
    np.isfinite(anchor_scores)
    & (anchor >= 0)
    & (anchor < 50000)
)

features["anchored_prf_score"] = anchor_matrix
report(
    "anchored_prf_score",
    anchor_matrix
)

load_source(
    "ce_v121c",
    O / "independent_ce_v121c_top300/holdout_top300.npz",
    "ids",
    "ce_scores",
    ce=True
)

load_source(
    "ce_v120d",
    O / "independent_ranker_v120d/holdout_top300_ce_ready.npz",
    "ids",
    "ce_scores",
    ce=True
)

load_source(
    "ce_v118d2",
    O / "hybrid_holdout_v118d2/pool_top300_ce_ready.npz",
    "ids",
    "ce_scores",
    ce=True
)

load_source(
    "hybrid_v119",
    O / "independent_hybrid_v119/holdout_top300.npz",
    "ids",
    "scores"
)

for name in ["V101", "V102", "V103"]:

    load_source(
        name,
        O / f"retriever_holdout_v118d2/{name}/fixed_holdout.npz",
        "predictions",
        ranked=True
    )

for path in sorted(
    (O / "sparse_holdout_v118d2")
    .glob("*holdout.npz")
):

    load_source(
        path.stem,
        path,
        "predictions",
        "scores",
        ranked=True
    )

print("\n===== PER-QUERY CE PARTS =====")

parts = (
    O / "independent_ce_v121c_top300/holdout_parts"
)

part_scores = np.full(
    (n, WIDTH),
    np.nan,
    dtype=np.float32
)

group_lookup = {
    int(g): i
    for i, g in enumerate(groups)
}

matched_parts = 0
conflicts = 0

for path in sorted(parts.glob("query_*.npz")):

    with np.load(path, allow_pickle=False) as d:

        g = int(d["global_index"].item())

        if g not in group_lookup:
            continue

        i = group_lookup[g]

        pi = d["candidate_ids"].reshape(-1)
        ps = d["scores"].reshape(-1)

        assert len(pi) == len(ps)

        matched_parts += 1

        for item, score in zip(pi, ps):

            target = candidate_lookup[i].get(
                int(item)
            )

            if target is None or not np.isfinite(score):
                continue

            old = part_scores[i, target]

            if np.isfinite(old) and not np.isclose(
                old, score, atol=1e-5, rtol=1e-5
            ):
                conflicts += 1
                continue

            part_scores[i, target] = score

print("Matched part files:", matched_parts)
print("Conflicting part values:", conflicts)

features["ce_v121c_parts"] = part_scores

report(
    "ce_v121c_parts",
    part_scores
)

print("\n===== CE SCORE COMPATIBILITY =====")

ce_names = [
    key
    for key in features
    if key == "original_ce"
    or key.startswith("ce_")
]

for i, a in enumerate(ce_names):

    for b in ce_names[i + 1:]:

        x = features[a]
        y = features[b]

        common = (
            np.isfinite(x) & np.isfinite(y)
        )

        count = int(common.sum())

        if count == 0:
            continue

        diff = np.abs(
            x[common] - y[common]
        )

        print(json.dumps({
            "source_a": a,
            "source_b": b,
            "overlap": count,
            "mean_abs_difference": float(
                diff.mean()
            ),
            "max_abs_difference": float(
                diff.max()
            ),
            "equal_fraction": float(
                np.isclose(
                    x[common],
                    y[common],
                    atol=1e-5,
                    rtol=1e-5
                ).mean()
            )
        }))

print("\n===== ANY CE COVERAGE =====")

ce_available = np.zeros(
    (n, WIDTH),
    dtype=bool
)

for name in ce_names:
    ce_available |= np.isfinite(features[name])

ce_gold = (
    ce_available
    & (candidates == gold[:, None])
).any(axis=1)

coverage = {
    "total_candidate_pairs": n * WIDTH,
    "any_ce_available": int(
        ce_available.sum()
    ),
    "any_ce_new_pairs": int(
        ce_available[:, old_k:].sum()
    ),
    "missing_ce_new_pairs": int(
        (~ce_available[:, old_k:]).sum()
    ),
    "gold_with_any_ce": int(
        ce_gold.sum()
    ),
    "new_gold_with_any_ce": int(
        (ce_gold & ~old_hit).sum()
    ),
    "recovered_gold_without_ce": int(
        (
            expanded_hit
            & ~old_hit
            & ~ce_gold
        ).sum()
    )
}

print(json.dumps(coverage, indent=2))

names = list(features)

matrix = np.stack([
    features[name]
    for name in names
], axis=2)

np.savez_compressed(
    OUT / "aligned_scores.npz",
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    base_ids=base_ids,
    old_hit=old_hit,
    ce_available=ce_available,
    features=matrix,
    feature_names=np.asarray(names)
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "coverage": coverage,
        "sources": summaries
    }, f, indent=2)

print("\n===== FINAL FEATURE STATUS =====")
print("Feature matrix:", matrix.shape)
print("Feature names:", names)
print("Saved:", OUT)
