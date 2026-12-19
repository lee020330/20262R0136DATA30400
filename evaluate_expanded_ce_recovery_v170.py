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
from functools import lru_cache
import json
import re
import html
import time
import os

import numpy as np
import torch
import lightgbm as lgb

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "expanded_ce_recovery_v170"
OUT.mkdir(parents=True, exist_ok=True)

BUDGET = 20
BATCH = 32
SEED = 42
START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

base = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

expanded = load(
    O / "expanded_ranker_v146b/expanded_features.npz"
)

semantic = load(
    O / "semantic_cache_v147a/aligned_scores.npz"
)

v167 = load(
    O / "expanded_multiview_v167/results.npz"
)

v168 = load(
    O / "model_consensus_v168/results.npz"
)

v169 = load(
    O / "confidence_reranker_v169/results.npz"
)

dense = load(
    O / "expanded_multiview_v167/expanded_dense_features.npz"
)

ids = base["ids"]
gold = base["gold"].reshape(-1)
groups = base["global_indices"].reshape(-1)

candidates = expanded["candidates"]
N, K = candidates.shape

for d in [semantic, v167, v168, v169]:

    assert np.array_equal(
        d["gold"].reshape(-1), gold
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        groups
    )

for d in [expanded, semantic, v167, dense]:

    assert np.array_equal(
        d["candidates"],
        candidates
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        groups
    )

for d in [v167, v168, v169]:

    assert np.array_equal(
        d["ids"], ids
    )

reference = v168["best_ranked"]

def gold_ranks(ranked):

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

baseline = gold_ranks(reference)

assert np.array_equal(
    baseline,
    v168["best_ranks"]
)

assert np.isclose(
    (baseline <= 10).mean(),
    0.736
)

valid = (
    (candidates >= 0)
    & (candidates < 50000)
)

lookup = []

for i in range(N):

    row = candidates[i, valid[i]]

    assert len(row) == len(np.unique(row))

    lookup.append({
        int(pid): j
        for j, pid in enumerate(candidates[i])
        if valid[i, j]
    })

    assert np.isin(
        ids[i], row
    ).all()

old_mask = np.stack([
    np.isin(candidates[i], ids[i])
    & valid[i]
    for i in range(N)
])

new_mask = valid & ~old_mask

labels = (
    candidates == gold[:, None]
) & valid

new_gold = (
    labels & new_mask
).any(axis=1)

names = [
    str(x)
    for x in semantic["feature_names"]
]

sem = semantic["features"]

ce = np.full(
    (N, K),
    np.nan,
    dtype=np.float32
)

source = np.zeros(
    (N, K),
    dtype=np.int8
)

for i in range(N):

    for j, pid in enumerate(ids[i]):

        col = lookup[i][int(pid)]

        ce[i, col] = base["ce"][i, j]
        source[i, col] = 1

ce_keys = [
    "ce_v121c_score",
    "ce_v121c_parts",
    "ce_v120d_score",
    "ce_v118d2_score"
]

accepted_sources = []

print("===== V170 CE CACHE VERIFICATION =====")

for code, name in enumerate(ce_keys, 2):

    if name not in names:
        continue

    value = sem[:, :, names.index(name)]

    available = (
        np.isfinite(value)
        & semantic["ce_available"].astype(bool)
        & valid
    )

    overlap = (
        available
        & old_mask
        & np.isfinite(ce)
    )

    if overlap.sum() < 100:

        print(
            "Skipped:", name,
            "insufficient overlap"
        )

        continue

    error = np.abs(
        value[overlap] - ce[overlap]
    )

    agreement = float(
        (error <= 0.01).mean()
    )

    print(json.dumps({
        "source": name,
        "overlap": int(overlap.sum()),
        "mae": float(error.mean()),
        "agreement": agreement
    }))

    if agreement < 0.99:

        print(
            "Skipped:", name,
            "score mismatch"
        )

        continue

    take = (
        available
        & ~np.isfinite(ce)
    )

    ce[take] = value[take]
    source[take] = code

    accepted_sources.append(name)

assert np.isfinite(
    ce[old_mask]
).all()

ce_before = ce.copy()

anchor_name = "anchored_prf_score"

assert anchor_name in names

anchor = sem[
    :, :, names.index(anchor_name)
]

expanded_score = v167[
    "expanded_multiview_scores"
]

assert expanded_score.shape == candidates.shape

def top_columns(scores, mask):

    cols = np.flatnonzero(mask)

    return cols[
        np.argsort(
            -np.nan_to_num(
                scores[cols],
                nan=-1e20,
                neginf=-1e20,
                posinf=1e20
            ),
            kind="stable"
        )
    ]

shortlist = np.full(
    (N, BUDGET),
    -1,
    dtype=np.int32
)

for i in range(N):

    missing = (
        new_mask[i]
        & ~np.isfinite(ce[i])
    )

    a = top_columns(
        anchor[i], missing
    )

    b = top_columns(
        expanded_score[i], missing
    )

    selected = []
    seen = set()

    for j in range(max(len(a), len(b))):

        for order in [a, b]:

            if j >= len(order):
                continue

            col = int(order[j])

            if col not in seen:

                selected.append(col)
                seen.add(col)

            if len(selected) >= BUDGET:
                break

        if len(selected) >= BUDGET:
            break

    shortlist[
        i, :len(selected)
    ] = selected

planned = np.zeros(
    (N, K),
    dtype=bool
)

for i in range(N):

    cols = shortlist[
        i, shortlist[i] >= 0
    ]

    planned[i, cols] = True

print("\n===== V170 INFERENCE PLAN =====")

print(json.dumps({
    "old_ce_pairs": int(
        (old_mask & np.isfinite(ce)).sum()
    ),
    "cached_new_ce_pairs": int(
        (new_mask & np.isfinite(ce)).sum()
    ),
    "planned_new_pairs": int(planned.sum()),
    "maximum_review_pairs": int(
        planned.sum() * 5
    ),
    "new_gold_total": int(new_gold.sum()),
    "new_gold_cached_before": int(
        (
            labels
            & new_mask
            & np.isfinite(ce)
        ).sum()
    ),
    "additional_gold_in_shortlist": int(
        (labels & planned).sum()
    )
}, indent=2))

progress_path = OUT / "ce_progress.npz"

done = np.zeros(
    N, dtype=bool
)

if progress_path.exists():

    progress = load(progress_path)

    assert np.array_equal(
        progress["candidates"],
        candidates
    )

    assert np.array_equal(
        progress["global_indices"],
        groups
    )

    assert np.array_equal(
        progress["shortlist"],
        shortlist
    )

    ce = progress["ce"]
    done = progress["done"]
    source = progress["source"]

    assert np.allclose(
        ce[old_mask],
        ce_before[old_mask]
    )

    print("Resumed:", int(done.sum()))

train = read(
    ROOT / "data/train_gold.json"
)

pids = read(
    O / "product_ids.json"
)

catalog = {
    p["item_id"]: p
    for p in read(ROOT / "data/catalog.json")
}

for g, y in zip(groups, gold):

    assert (
        train[int(g)]["item_id"]
        == pids[int(y)]
    )

def text(x):

    if isinstance(x, list):
        return " ".join(map(text, x))

    return re.sub(
        r"\s+",
        " ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

def save_progress():

    temp = OUT / "ce_progress.tmp.npz"

    np.savez_compressed(
        temp,
        candidates=candidates,
        global_indices=groups,
        shortlist=shortlist,
        ce=ce,
        source=source,
        done=done
    )

    os.replace(temp, progress_path)

if not done.all():

    assert torch.cuda.is_available()

    model_path = O / "reviewwise_v25/best"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            model_path,
            num_labels=1,
            local_files_only=True
        )
        .cuda()
        .eval()
    )

    def enc(value, budget):

        return tokenizer.encode(
            value,
            add_special_tokens=False,
            truncation=True,
            max_length=budget
        )

    @lru_cache(maxsize=5000)
    def query_tokens(g):

        rr = [
            text(r.get("text", ""))
            for r in train[int(g)]["reviews"]
            if isinstance(r, dict)
        ]

        rr = [
            r for r in rr if r
        ][:5] or [""]

        return [
            enc(r, 160)
            for r in rr
        ]

    @lru_cache(maxsize=50000)
    def product_tokens(pid):

        p = catalog[pids[int(pid)]]

        title = enc(
            text(p.get("title")),
            64
        )

        rest = enc(
            " ".join(
                text(p.get(k))
                for k in [
                    "store",
                    "features",
                    "description"
                ]
            ),
            125 - len(title)
        )

        return (
            title
            + [tokenizer.sep_token_id]
            + rest
        )

    @torch.inference_mode()
    def score_candidates(g, candidate_ids):

        rr = query_tokens(int(g))
        nr = len(rr)

        scores = []

        chunk = max(1, BATCH // nr)

        for start in range(
            0, len(candidate_ids), chunk
        ):

            cc = candidate_ids[
                start:start+chunk
            ]

            items = []

            for pid in cc:

                p = product_tokens(int(pid))

                for q in rr:

                    x = (
                        tokenizer
                        .build_inputs_with_special_tokens(
                            q, p
                        )
                    )

                    items.append({
                        "input_ids": x,
                        "attention_mask": [1] * len(x),
                        "token_type_ids": (
                            tokenizer
                            .create_token_type_ids_from_sequences(
                                q, p
                            )
                        )
                    })

            batch = tokenizer.pad(
                items,
                padding=True,
                return_tensors="pt"
            )

            batch = {
                k: v.cuda()
                for k, v in batch.items()
            }

            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=torch.cuda.is_bf16_supported()
            ):

                values = (
                    model(**batch)
                    .logits.float()
                    .reshape(len(cc), nr)
                )

            value = (
                0.5 * values.mean(dim=1)
                + 0.5 * values.max(dim=1).values
            )

            scores.append(
                value.cpu().numpy()
            )

        return np.concatenate(
            scores
        ).astype(np.float32)

    print("\n===== V170 CONTROL REPLAY =====")

    errors = []

    for i in range(5):

        replay = score_candidates(
            groups[i],
            ids[i, :10]
        )

        errors.extend(
            np.abs(
                replay - base["ce"][i, :10]
            ).tolist()
        )

    errors = np.asarray(errors)

    print(json.dumps({
        "pairs": len(errors),
        "mae": float(errors.mean()),
        "max_error": float(errors.max())
    }))

    assert errors.max() < 0.02

    print("\n===== V170 GPU INFERENCE =====")

    torch.cuda.reset_peak_memory_stats()

    pending = np.flatnonzero(~done)

    scored_pairs = 0

    for count, i in enumerate(pending, 1):

        cols = shortlist[
            i, shortlist[i] >= 0
        ]

        cols = cols[
            ~np.isfinite(ce[i, cols])
        ]

        if len(cols):

            values = score_candidates(
                groups[i],
                candidates[i, cols]
            )

            assert np.isfinite(values).all()

            ce[i, cols] = values
            source[i, cols] = 100

            scored_pairs += len(cols)

        done[i] = True

        if (
            count % 25 == 0
            or count == len(pending)
        ):

            save_progress()

            print(json.dumps({
                "completed": int(done.sum()),
                "total": N,
                "new_pairs_scored": scored_pairs,
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                ),
                "peak_vram_gb": round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3,
                    3
                )
            }), flush=True)

    del model
    torch.cuda.empty_cache()

assert done.all()

available = np.isfinite(ce) & valid

assert available[old_mask].all()
assert available[planned].all()

print("\n===== V170 UPDATED CE COVERAGE =====")

print(json.dumps({
    "ce_pairs_before": int(
        np.isfinite(ce_before).sum()
    ),
    "ce_pairs_after": int(
        available.sum()
    ),
    "newly_scored_pairs": int(
        (source == 100).sum()
    ),
    "new_gold_with_ce_before": int(
        (
            labels
            & new_mask
            & np.isfinite(ce_before)
        ).sum()
    ),
    "new_gold_with_ce_after": int(
        (
            labels
            & new_mask
            & available
        ).sum()
    ),
    "candidate_recall_with_ce": float(
        (labels & available)
        .any(axis=1).mean()
    )
}, indent=2))

def masked_z(x, mask):

    x = np.where(
        mask,
        x,
        np.nan
    ).astype(np.float32)

    finite = np.isfinite(x)

    count = finite.sum(
        axis=1,
        keepdims=True
    ).clip(min=1)

    mean = np.where(
        finite, x, 0
    ).sum(
        axis=1,
        keepdims=True
    ) / count

    diff = np.where(
        finite,
        x - mean,
        0
    )

    std = np.sqrt(
        (diff ** 2).sum(
            axis=1,
            keepdims=True
        ) / count
    )

    return np.where(
        finite,
        diff / (std + 1e-8),
        np.nan
    ).astype(np.float32)

reference_rank = np.full(
    (N, K),
    np.nan,
    dtype=np.float32
)

for i in range(N):

    for j, pid in enumerate(reference[i]):

        reference_rank[
            i, lookup[i][int(pid)]
        ] = j + 1

common = expanded[
    "common"
].astype(np.float32)

dense_features = dense[
    "features"
].astype(np.float32)

ce_normalized = masked_z(
    ce, available
)

ce_only_features = np.stack([
    ce,
    ce_normalized
], axis=2)

X_common = np.concatenate([
    common,
    dense_features,
    ce_only_features
], axis=2)

X_reference = np.concatenate([
    X_common,
    np.stack([
        1.0 / reference_rank,
        old_mask.astype(np.float32)
    ], axis=2)
], axis=2)

for x in [X_common, X_reference]:

    x[~np.isfinite(x)] = np.nan

def metrics(ranks):

    gain = (
        (baseline > 10)
        & (ranks <= 10)
    )

    loss = (
        (baseline <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [
                1, 5, 10, 20,
                30, 50, 100, 300, 500
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "new_gold_top10": int(
            (
                (ranks <= 10)
                & new_gold
            ).sum()
        )
    }

def train_oof(X, mask, name):

    pred = np.full(
        (N, K),
        -np.inf,
        dtype=np.float32
    )

    splitter = GroupKFold(
        n_splits=5
    )

    for fold, (tr, va) in enumerate(
        splitter.split(
            candidates,
            groups=gold
        ),
        1
    ):

        selected = tr[
            (labels[tr] & mask[tr])
            .any(axis=1)
        ]

        x = np.concatenate([
            X[i, mask[i]]
            for i in selected
        ])

        y = np.concatenate([
            labels[i, mask[i]]
            for i in selected
        ]).astype(np.int32)

        sizes = mask[
            selected
        ].sum(axis=1)

        assert len(x) == sizes.sum()

        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            lambdarank_truncation_level=13,
            label_gain=[0, 1],
            n_estimators=200,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=100,
            reg_alpha=1.0,
            reg_lambda=5.0,
            colsample_bytree=0.75,
            random_state=SEED,
            n_jobs=4,
            verbosity=-1
        )

        ranker.fit(
            x,
            y,
            group=sizes.tolist()
        )

        for i in va:

            pred[i, mask[i]] = (
                ranker.predict(
                    X[i, mask[i]]
                )
            )

        ranker.booster_.save_model(
            str(
                OUT / f"{name}_fold{fold}.txt"
            )
        )

        print(json.dumps({
            "model": name,
            "fold": fold,
            "training_groups": len(selected),
            "features": X.shape[2]
        }), flush=True)

    assert np.isfinite(
        pred[mask]
    ).all()

    return pred

def direct_rank(scores):

    ranked = np.full(
        (N, K),
        -1,
        dtype=np.int32
    )

    for i in range(N):

        order = top_columns(
            scores[i],
            np.isfinite(scores[i]) & valid[i]
        )

        row = candidates[i, order].tolist()

        seen = set(row)

        row.extend([
            int(pid)
            for pid in candidates[i, valid[i]]
            if int(pid) not in seen
        ])

        ranked[i, :len(row)] = row

    return ranked

def promote(
    scores,
    margin,
    new_only=True
):

    ranked = np.full(
        (N, K),
        -1,
        dtype=np.int32
    )

    modified = 0
    promoted_new = 0

    for i in range(N):

        row = reference[i].tolist()
        seen = set(row)

        row.extend([
            int(p)
            for p in candidates[i, valid[i]]
            if int(p) not in seen
        ])

        incumbent_positions = [
            j for j in range(5, 10)
            if np.isfinite(
                scores[i, lookup[i][row[j]]]
            )
        ]

        challenger_positions = [
            j for j in range(10, len(row))
            if np.isfinite(
                scores[i, lookup[i][row[j]]]
            )
            and (
                not new_only
                or new_mask[
                    i, lookup[i][row[j]]
                ]
            )
        ]

        if (
            incumbent_positions
            and challenger_positions
        ):

            weakest = min(
                incumbent_positions,
                key=lambda j: scores[
                    i, lookup[i][row[j]]
                ]
            )

            strongest = max(
                challenger_positions,
                key=lambda j: scores[
                    i, lookup[i][row[j]]
                ]
            )

            finite_scores = scores[
                i, np.isfinite(scores[i])
            ]

            scale = max(
                float(finite_scores.std()),
                1e-8
            )

            delta = (
                scores[i, lookup[i][row[strongest]]]
                - scores[i, lookup[i][row[weakest]]]
            ) / scale

            if delta > margin:

                promoted_new += int(
                    new_mask[
                        i, lookup[i][row[strongest]]
                    ]
                )

                row[weakest], row[strongest] = (
                    row[strongest],
                    row[weakest]
                )

                modified += 1

        ranked[i, :len(row)] = row

    return ranked, modified, promoted_new

before_available = (
    np.isfinite(ce_before)
    & valid
)

X_before = X_common.copy()

X_before[:, :, -2] = ce_before

X_before[:, :, -1] = masked_z(
    ce_before,
    before_available
)

configs = [
    (
        "cached_ce_control",
        X_before,
        before_available
    ),
    (
        "completed_ce_common",
        X_common,
        available
    ),
    (
        "completed_ce_reference",
        X_reference,
        available
    )
]

results = []
rank_bank = [baseline]
saved = {}

print("\n===== V170 BASELINE =====")

print(json.dumps(
    metrics(baseline),
    indent=2
))

def report(name, mode, ranked, extra):

    ranks = gold_ranks(ranked)

    result = {
        "model": name,
        "mode": mode,
        **extra,
        **metrics(ranks)
    }

    results.append(result)
    rank_bank.append(ranks)

    print(json.dumps(result))

    return ranks

for name, X, mask in configs:

    print("\n===== TRAINING:", name, "=====")

    pred = train_oof(
        X, mask, name
    )

    saved[f"{name}_scores"] = pred

    ranked = direct_rank(pred)

    ranks = report(
        name,
        "direct",
        ranked,
        {}
    )

    saved[f"{name}_direct_ranks"] = ranks
    saved[f"{name}_direct_ranked"] = ranked

    for margin in [0.0, 0.5, 1.0, 1.5]:

        for new_only in [True, False]:

            ranked, modified, promoted_new = (
                promote(
                    pred,
                    margin,
                    new_only
                )
            )

            tag = (
                f"{name}_m{margin}"
                f"_new{int(new_only)}"
            )

            ranks = report(
                name,
                "promotion",
                ranked,
                {
                    "margin": margin,
                    "new_only": new_only,
                    "modified": modified,
                    "promoted_new": promoted_new
                }
            )

            saved[f"{tag}_ranks"] = ranks
            saved[f"{tag}_ranked"] = ranked

old_oracle = v169[
    "global_oracle"
]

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

results.sort(
    key=lambda x: (
        x["R@10"],
        x["R@20"]
    ),
    reverse=True
)

print("\n===== V170 FINAL COMPARISON =====")

for result in results:
    print(json.dumps(result))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    ce_before=ce_before,
    ce=ce,
    ce_available=available,
    source=source,
    shortlist=shortlist,
    baseline_ranks=baseline,
    reference_ranked=reference,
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
        "baseline": metrics(baseline),
        "accepted_ce_sources": accepted_sources,
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Original CE checkpoint not modified.")
print("Exploratory group OOF evaluation only.")
