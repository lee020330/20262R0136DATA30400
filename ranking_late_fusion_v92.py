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
from pathlib import Path
from itertools import product
import numpy as np

O = Path("outputs")
S = O / "late_fusion_v92"
S.mkdir(parents=True, exist_ok=True)

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}

A = load(O / "attribute_rank_v82/best_tune.npz")
B = load(O / "ranking_fusion_v75/best_tune.npz")

ids = A["ids"]
mask = A["mask"].astype(bool)
gold = A["gold"]
ix = A["indices"]

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

ref = load(O / "hybrid_retrieval_v15/pool_top300.npz")

assert len(ix) == 1000
assert len(np.unique(ix)) == len(ix)
assert np.array_equal(ix, ref["tune_indices"])
assert not np.intersect1d(ix, ref["holdout_indices"]).size
assert np.array_equal(gold, ref["gold"][ix])

for k in ("ids", "mask", "gold", "indices"):
    assert np.array_equal(A[k], B[k]), k

assert np.isfinite(A["scores"][mask]).all()
assert np.isfinite(B["scores"][mask]).all()

print("BASE ALIGNMENT PASSED")
print("TUNE ONLY")

def find_full(folder, filename):
    paths = sorted(
        (O / folder).rglob(filename),
        reverse=True
    )

    for p in paths:
        z = load(p)

        if "ids" in z and len(z["ids"]) == 1000:
            print("USING", p.as_posix(), flush=True)
            return z

    raise FileNotFoundError((folder, filename))

def align(z):
    target_global = vi[ix]

    candidates = []

    if "global_indices" in z:
        candidates.append(
            (z["global_indices"], target_global)
        )

    if "indices" in z:
        candidates.append((z["indices"], ix))
        candidates.append(
            (z["indices"], target_global)
        )

    for source, target in candidates:
        if len(np.unique(source)) != len(source):
            continue

        lookup = {
            int(v): j
            for j, v in enumerate(source)
        }

        if not all(int(v) in lookup for v in target):
            continue

        order = np.array(
            [lookup[int(v)] for v in target]
        )

        if np.array_equal(z["gold"][order], gold):
            return order

    raise RuntimeError("Query alignment failed")

def ranking(score):
    order = np.argsort(
        -np.where(mask, score, -np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(
        ids, order, axis=1
    )

    valid = np.take_along_axis(
        mask, order, axis=1
    )

    return np.where(valid, pred, -1)

def hits(pred, k=10):
    return (
        pred[:, :k] == gold[:, None]
    ).any(1)

def metrics(pred):
    return {
        f"R{k}": float(hits(pred, k).mean())
        for k in (1, 5, 10, 20, 50, 100)
        if k <= pred.shape[1]
    }

def score_ranks(scores, valid):
    order = np.argsort(
        -np.where(valid, scores, -np.inf),
        axis=1,
        kind="stable"
    )

    ranks = np.argsort(order, axis=1) + 1

    return np.where(valid, ranks, np.inf)

def map_scores(z, values, available=None):
    order = align(z)
    src_ids = z["ids"][order]
    src_values = values[order]

    valid = (
        (src_ids >= 0)
        & np.isfinite(src_values)
    )

    if available is not None:
        valid &= available[order].astype(bool)

    src_ranks = score_ranks(src_values, valid)

    result = np.full(
        ids.shape, np.inf, dtype=np.float32
    )

    for i in range(len(ids)):
        lookup = {
            int(p): float(r)
            for p, r in zip(
                src_ids[i], src_ranks[i]
            )
            if np.isfinite(r)
        }

        for j in np.flatnonzero(mask[i]):
            result[i, j] = lookup.get(
                int(ids[i, j]), np.inf
            )

    coverage = (
        np.isfinite(result).sum()
        / max(1, mask.sum())
    )

    return result, float(coverage)

def rrf(r, k=30):
    return k / (k + r)

pred82 = ranking(A["scores"])
pred75 = ranking(B["scores"])

assert abs(metrics(pred82)["R10"] - .709) < 1e-8
assert abs(metrics(pred75)["R10"] - .705) < 1e-8

base_hit = hits(pred82)

print("V75 BASE", metrics(pred75))
print("V82 BASE", metrics(pred82))

V89 = find_full(
    "idf_late_bert_v89",
    "late_scores.npz"
)

V90 = find_full(
    "field_late_bert_v90",
    "field_scores.npz"
)

V91 = find_full(
    "review_late_bert_v91",
    "field_scores.npz"
)

signals = {}

def add_signal(name, z, values, available=None):
    ranks, coverage = map_scores(
        z, values, available
    )

    signals[name] = ranks

    print(
        "SIGNAL", name,
        "coverage", round(coverage, 4),
        flush=True
    )

for key in (
    "meanmax",
    "peak",
    "reverse",
    "idf05",
    "idf10",
    "idf20",
    "idfclip"
):
    if key in V89:
        add_signal(
            "V89_" + key,
            V89,
            V89[key]
        )

for name, z in (
    ("V90", V90),
    ("V91", V91)
):
    scores = z["scores"]
    available = z["available"].astype(bool)
    fields = [str(f) for f in z["fields"]]

    assert scores.shape == available.shape
    assert scores.shape[-1] == len(fields)

    print(name, "FIELDS", fields)

    for j, field in enumerate(fields):
        add_signal(
            name + "_" + field,
            z,
            scores[:, :, j],
            available[:, :, j]
        )

    for tag, weights in (
        ("equal", {
            "title": 1,
            "store": 1,
            "features": 1,
            "description": 1
        }),
        ("title_strong", {
            "title": 4,
            "store": 1,
            "features": 2,
            "description": 1
        }),
        ("no_description", {
            "title": 3,
            "store": 1,
            "features": 2,
            "description": 0
        })
    ):
        w = np.array(
            [weights.get(f, 1) for f in fields],
            dtype=np.float32
        )

        usable = available & np.isfinite(scores)
        weight = usable * w[None, None, :]

        denom = weight.sum(-1)

        combined = (
            np.where(usable, scores, 0)
            * weight
        ).sum(-1) / np.maximum(denom, 1e-8)

        add_signal(
            name + "_" + tag,
            z,
            combined,
            denom > 0
        )

for name, folder in (
    ("V88_best", "late_bert_v88"),
    ("V89_best", "idf_late_bert_v89"),
    ("V90_best", "field_late_bert_v90"),
    ("V91_best", "review_late_bert_v91")
):
    try:
        z = find_full(folder, "best_tune.npz")

        if z["scores"].ndim == 2:
            add_signal(
                name, z, z["scores"]
            )

    except (FileNotFoundError, KeyError) as e:
        print("OPTIONAL SIGNAL SKIPPED", name, e)

print("\n===== SIGNAL DIAGNOSTICS =====")

for name, ranks in signals.items():
    pred = ranking(rrf(ranks))
    h = hits(pred)

    print(
        name,
        metrics(pred),
        "recover", int((h & ~base_hit).sum()),
        "risk", int((~h & base_hit).sum()),
        "oracle", float((h | base_hit).mean()),
        flush=True
    )

def normalize(scores):
    result = np.zeros(
        scores.shape, dtype=np.float64
    )

    for i in range(len(scores)):
        v = scores[i, mask[i]]
        result[i, mask[i]] = (
            (v - v.mean())
            / max(v.std(), 1e-8)
        )

    return result

anchors = {
    "V75": B["scores"],
    "V82": A["scores"]
}

anchor_norm = {
    k: normalize(v)
    for k, v in anchors.items()
}

anchor_ranks = {
    k: score_ranks(v, mask)
    for k, v in anchors.items()
}

records = []
best = None

def trial(score, config, pred=None):
    global best

    if pred is None:
        pred = ranking(score)

    h = hits(pred)
    m = metrics(pred)

    info = {
        **config,
        **m,
        "gain": int((h & ~base_hit).sum()),
        "loss": int((~h & base_hit).sum())
    }

    records.append(info)

    key = (
        m["R10"],
        m["R5"],
        m["R1"]
    )

    if best is None or key > best[0]:
        best = (
            key,
            info.copy(),
            pred.copy(),
            score.copy()
        )

        print("NEW BEST", info, flush=True)

for name, score in anchors.items():
    trial(
        score,
        {"anchor": name, "method": "original"}
    )

print("\n===== SINGLE SIGNAL FUSION =====")

for anchor in anchors:
    for name, ranks in signals.items():
        for k in (10, 30, 60):
            signal = rrf(ranks, k)

            for weight in (.05, .1, .25, .5, 1.):
                score = (
                    rrf(anchor_ranks[anchor], k)
                    + weight * signal
                )

                trial(score, {
                    "anchor": anchor,
                    "method": "rrf",
                    "signal": name,
                    "k": k,
                    "weight": weight
                })

        for weight in (.05, .1, .25, .5):
            score = (
                anchor_norm[anchor]
                + weight * rrf(ranks, 30)
            )

            trial(score, {
                "anchor": anchor,
                "method": "normalized",
                "signal": name,
                "weight": weight
            })

print("\n===== GROUP FUSION =====")

groups = {
    "reverse": [
        "V89_reverse"
    ],
    "idf": [
        "V89_idf05",
        "V89_idf10",
        "V89_idf20"
    ],
    "field": [
        "V90_title_strong",
        "V90_no_description"
    ],
    "review": [
        "V91_title_strong",
        "V91_no_description"
    ]
}

group_scores = {}

for name, keys in groups.items():
    parts = [
        rrf(signals[k], 30)
        for k in keys
        if k in signals
    ]

    if parts:
        group_scores[name] = np.mean(
            parts, axis=0
        )

zero = np.zeros(ids.shape, dtype=np.float32)

for anchor in anchors:
    original = rrf(
        anchor_ranks[anchor], 30
    )

    for wr, wi, wf, wv in product(
        (0., .1, .25),
        (0., .1, .25, .5),
        (0., .1, .25, .5),
        (0., .1, .25)
    ):
        score = (
            original
            + wr * group_scores.get("reverse", zero)
            + wi * group_scores.get("idf", zero)
            + wf * group_scores.get("field", zero)
            + wv * group_scores.get("review", zero)
        )

        trial(score, {
            "anchor": anchor,
            "method": "group_rrf",
            "reverse": wr,
            "idf": wi,
            "field": wf,
            "review": wv
        })

print("\n===== BOUNDARY FUSION =====")

for anchor in anchors:
    ranks = anchor_ranks[anchor]

    for protected, end in (
        (3, 20),
        (5, 20),
        (5, 30),
        (7, 20),
        (7, 30)
    ):
        active = (
            mask
            & (ranks > protected)
            & (ranks <= end)
        )

        for name, signal in group_scores.items():
            for weight in (.1, .25, .5, 1.):
                raw = (
                    rrf(ranks, 30)
                    + weight * signal
                )

                local_order = np.argsort(
                    -np.where(active, raw, -np.inf),
                    axis=1,
                    kind="stable"
                )

                score = -ranks.astype(np.float64)

                for i in range(len(ids)):
                    jj = local_order[i]
                    jj = jj[active[i, jj]]

                    score[i, jj] = -np.arange(
                        protected + 1,
                        protected + 1 + len(jj)
                    )

                trial(score, {
                    "anchor": anchor,
                    "method": "boundary",
                    "protected": protected,
                    "end": end,
                    "signal": name,
                    "weight": weight
                })

_, info, pred, score = best

np.savez_compressed(
    S / "best_tune.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    scores=np.where(mask, score, -np.inf),
    predictions=pred
)

np.savez_compressed(
    S / "late_ranks.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    **signals
)

(S / "best.json").write_text(
    json.dumps(info, indent=2),
    encoding="utf-8"
)

(S / "trials.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n===== V92 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x: (
        -x["R10"],
        -x["R5"],
        -x["R1"]
    )
)[:15]:
    print(r)

print("\nTOTAL TRIALS", len(records))
print("V92 BEST", info)

hit = pred == gold[:, None]

rank = np.where(
    hit.any(1),
    hit.argmax(1) + 1,
    9999
)

print("\n===== V92 ERROR ANALYSIS =====")

for lo, hi in (
    (1, 5),
    (6, 10),
    (11, 12),
    (13, 15),
    (16, 20),
    (21, 30),
    (31, 50),
    (51, 100),
    (9999, 9999)
):
    print(
        f"Rank {lo}-{hi}:",
        int(((rank >= lo) & (rank <= hi)).sum())
    )

print("OUTPUT", S)
print("V92 FINISHED - TUNE ONLY")
