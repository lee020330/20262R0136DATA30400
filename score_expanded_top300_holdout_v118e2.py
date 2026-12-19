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
import argparse
import json
import re
import html
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--eval-queries", type=int, default=1000)
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()

root = Path(__file__).resolve().parent
O = root / "outputs"
S = O / "expanded_ce_holdout_v118e2"
S.mkdir(exist_ok=True)

assert torch.cuda.is_available()
assert a.batch >= 5

torch.manual_seed(42)
started = time.time()

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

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


with np.load(
    O / "hybrid_holdout_v118d2/pool_top300_holdout.npz"
) as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()

with np.load(
    O / "expanded_ce_holdout_v118e/results_1000.npz"
) as z:
    old_ids = z["ids"].copy()
    old_mask = z["mask"].astype(bool)
    old_scores = z["scores"].copy()

    assert np.array_equal(ix, z["indices"])
    assert np.array_equal(gold, z["gold"])

with np.load(
    O / "expanded_fusion_holdout_v118f/fixed_holdout.npz"
) as z:
    base = z["predictions"].copy()
    base_ids = z["ids"].copy()
    base_mask = z["mask"].astype(bool)
    base_scores = z["scores"].copy()

    assert np.array_equal(ix, z["indices"])
    assert np.array_equal(gold, z["gold"])

assert ids.shape == (1000, 300)
assert old_ids.shape == (1000, 200)
assert np.isfinite(old_scores[old_mask]).all()
assert np.array_equal(ids[:, :10], base[:, :10])

cached = np.zeros(ids.shape, dtype=bool)
ce_cache = np.full(ids.shape, -np.inf, dtype=np.float32)

anchor = np.full(
    ids.shape, -np.inf, dtype=np.float64
)

for i in range(len(ids)):

    old_lookup = {
        int(p): float(s)
        for p, s, valid in zip(
            old_ids[i], old_scores[i], old_mask[i]
        )
        if valid
    }

    base_lookup = {
        int(p): float(s)
        for p, s, valid in zip(
            base_ids[i], base_scores[i], base_mask[i]
        )
        if valid
    }

    current = set(map(int, ids[i, mask[i]]))

    assert set(old_lookup).issubset(current)
    assert set(base_lookup).issubset(current)

    for j in np.flatnonzero(mask[i]):

        p = int(ids[i, j])

        if p in old_lookup:
            cached[i, j] = True
            ce_cache[i, j] = old_lookup[p]

        if p in base_lookup:
            anchor[i, j] = base_lookup[p]

pending = mask & ~cached

assert cached.sum() == old_mask.sum()

old_coverage = (
    (ids == gold[:, None]) & cached
).any(1)

new_coverage = (
    (ids == gold[:, None]) & mask
).any(1)

base_hit = (
    base[:, :10] == gold[:, None]
).any(1)

assert abs(base_hit.mean() - .711) < 1e-8

print("V98 BASELINE", float(base_hit.mean()))
print("OLD COVERAGE", float(old_coverage.mean()))
print("NEW COVERAGE", float(new_coverage.mean()))
print("RECOVERED GOLD", int(
    (new_coverage & ~old_coverage).sum()
))
print("CACHE REUSE", int(cached.sum()))
print("NEW CE REQUIRED", int(pending.sum()))
print("ALIGNMENT PASSED")

assert cached.sum()==200000
assert pending.sum()==100000

with np.load(
    O/"hybrid_holdout_v118d2/pool_top300_ce_ready.npz"
) as ready:
    assert np.array_equal(ids,ready["ids"])
    assert np.array_equal(mask,ready["mask"])
    assert np.array_equal(ix,ready["indices"])
    assert np.array_equal(gold,ready["gold"])
    assert np.array_equal(cached,ready["cached"])
    assert np.array_equal(pending,ready["pending"])
    assert np.array_equal(
        ce_cache[cached],
        ready["ce_scores"][cached]
    )

print("TOP300 CACHE AUDIT PASSED")
print("GPU INFERENCE ONLY")
print("NO PARAMETER SEARCH")

print("NO HOLDOUT TUNING")
print("NO TRAINING")


with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:
    assert np.array_equal(ix, z["holdout_indices"])
    assert np.array_equal(gold, z["gold"][ix])
    assert not np.intersect1d(
        ix, z["tune_indices"]
    ).size

assert ids.shape == (1000, 300)
assert np.array_equal(mask, ids >= 0)
assert np.array_equal(cached | pending, mask)
assert not (cached & pending).any()
assert np.isfinite(ce_cache[cached]).all()

for i in range(len(ids)):
    valid_ids = ids[i, mask[i]]
    assert len(valid_ids) == len(np.unique(valid_ids))

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

rows = read(root / "data/train_gold.json")
pids = read(O / "product_ids.json")

cat = {
    str(x["item_id"]): x
    for x in read(root / "data/catalog.json")
}

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

assert np.array_equal(
    gold,
    [mp[str(rows[int(vi[i])]["item_id"])] for i in ix]
)

assert len(cat) == len(pids) == 50000
assert ((ids[mask] >= 0) & (ids[mask] < len(pids))).all()

modelpath = O / "reviewwise_v25/best"

tok = AutoTokenizer.from_pretrained(
    modelpath,
    local_files_only=True
)

model = AutoModelForSequenceClassification.from_pretrained(
    modelpath,
    num_labels=1,
    local_files_only=True
).cuda().eval()

def enc(x, n):
    return tok.encode(
        x,
        add_special_tokens=False,
        truncation=True,
        max_length=n
    )

def qtokens(row):
    rr = [
        text(r.get("text", ""))
        for r in row["reviews"]
        if isinstance(r, dict)
    ]

    rr = [r for r in rr if r][:5] or [""]

    return [enc(r, 160) for r in rr]

def ptokens(c):
    x = cat[str(pids[int(c)])]

    title = enc(
        text(x.get("title")),
        64
    )

    rest = enc(
        " ".join(
            text(x.get(k))
            for k in (
                "store",
                "features",
                "description"
            )
        ),
        125 - len(title)
    )

    return title + [tok.sep_token_id] + rest

from functools import lru_cache

P = lru_cache(maxsize=50000)(ptokens)

Q = [
    qtokens(rows[int(vi[i])])
    for i in ix
]

@torch.inference_mode()
def forward(qs, ps):
    items = []

    for q, p in zip(qs, ps):
        x = tok.build_inputs_with_special_tokens(q, p)

        assert len(x) <= model.config.max_position_embeddings

        items.append({
            "input_ids": x,
            "attention_mask": [1] * len(x),
            "token_type_ids":
                tok.create_token_type_ids_from_sequences(q, p)
        })

    batch = {
        k: v.cuda()
        for k, v in tok.pad(
            items,
            padding=True,
            return_tensors="pt"
        ).items()
    }

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        logits = model(**batch).logits.float().flatten()

    return logits

@torch.inference_mode()
def score(i, candidates):
    rr = Q[i]
    n = len(rr)
    chunk = max(1, a.batch // n)

    result = []

    for start in range(0, len(candidates), chunk):
        cc = candidates[start:start + chunk]

        qs = [
            r
            for c in cc
            for r in rr
        ]

        ps = [
            P(int(c))
            for c in cc
            for r in rr
        ]

        v = forward(qs, ps).reshape(len(cc), n)

        agg = (
            .5 * v.mean(-1)
            + .5 * v.max(-1).values
        )

        result.append(agg.cpu().numpy())

    if not result:
        return np.empty(0, dtype=np.float32)

    return np.concatenate(result)

print("===== V118E-2 CACHE VALIDATION =====")

errors = []

for i in range(8):
    pos = np.flatnonzero(cached[i])[:12]

    rebuilt = score(i, ids[i, pos])
    original = ce_cache[i, pos]

    errors.extend(
        np.abs(rebuilt - original).tolist()
    )

max_error = float(np.max(errors))
mean_error = float(np.mean(errors))

print("CACHE MAX ERROR", max_error)
print("CACHE MEAN ERROR", mean_error)

assert max_error <= 1e-4, "V25 cache mismatch"

print("CACHE VALIDATION PASSED")

scores = ce_cache.copy()
done = cached.copy()

progress = S / "scores_progress.npz"

tmp_progress = S / "scores_progress.tmp.npz"

resume_path = progress

if tmp_progress.exists():

    if (
        not progress.exists()
        or tmp_progress.stat().st_mtime
        > progress.stat().st_mtime
    ):
        resume_path = tmp_progress

if resume_path.exists():
    with np.load(resume_path) as z:
        assert np.array_equal(z["indices"], ix)
        assert np.array_equal(z["gold"], gold)
        assert np.array_equal(z["ids"], ids)
        assert np.array_equal(z["mask"], mask)

        scores = z["scores"].copy()
        done = z["done"].astype(bool)

    assert not (done & ~mask).any()
    assert done[cached].all()
    assert np.isfinite(scores[done]).all()
    assert np.array_equal(
        scores[cached],
        ce_cache[cached]
    )

    print(
        "RESUMED NEW PAIRS",
        int((done & pending).sum())
    )


def checkpoint():

    tmp = S / "scores_progress.tmp.npz"

    np.savez_compressed(
        tmp,
        indices=ix,
        gold=gold,
        ids=ids,
        mask=mask,
        scores=scores,
        done=done
    )

    for attempt in range(20):

        try:
            tmp.replace(progress)
            return

        except PermissionError:

            if attempt == 19:
                print(
                    "CHECKPOINT TEMP RETAINED",
                    tmp,
                    flush=True
                )
                raise

            time.sleep(.5)


limit = min(
    8 if a.smoke else a.eval_queries,
    len(ids)
)

assert limit > 0

print("===== V118E-2 EXPANDED CROSS ENCODER =====")
print("EVALUATION QUERIES", limit)
print("TOTAL CACHED PAIRS", int(cached.sum()))
print("TOTAL NEW PAIRS", int(pending.sum()))
print(
    "REMAINING PAIRS",
    int((mask[:limit] & ~done[:limit]).sum())
)

computed = 0

try:
    for i in tqdm(
        range(limit),
        desc="V118E-2 new candidates"
    ):
        pos = np.flatnonzero(
            mask[i] & ~done[i]
        )

        if len(pos):
            values = score(
                i,
                ids[i, pos]
            )

            assert np.isfinite(values).all()

            scores[i, pos] = values
            done[i, pos] = True
            computed += len(pos)

        if (i + 1) % 25 == 0:
            checkpoint()

except KeyboardInterrupt:
    checkpoint()
    print("INTERRUPTED - PROGRESS SAVED")
    raise SystemExit(130)

checkpoint()

assert done[:limit][mask[:limit]].all()

m = mask[:limit]
g = gold[:limit]

def ranking(values, valid):
    order = np.argsort(
        -np.where(valid, values, -np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(
        ids[:limit],
        order,
        axis=1
    )

    valid_order = np.take_along_axis(
        valid,
        order,
        axis=1
    )

    return np.where(valid_order, pred, -1)

def metrics(pred):
    return {
        f"R{k}": float(
            (pred[:, :k] == g[:, None]).any(1).mean()
        )
        for k in (1, 5, 10, 20, 50, 100, 150, 200, 250, 300)
        if k <= pred.shape[1]
    }

base_pred = base[:limit]

old_ce_pred = ranking(
    scores[:limit],
    cached[:limit]
)[:, :200]

new_ce_pred = ranking(
    scores[:limit],
    m
)

base_hit = (
    base_pred[:, :10] == g[:, None]
).any(1)

new_hit = (
    new_ce_pred[:, :10] == g[:, None]
).any(1)

old_coverage = (
    (ids[:limit] == g[:, None])
    & cached[:limit]
).any(1)

new_coverage = (
    (ids[:limit] == g[:, None])
    & m
).any(1)

recovered = new_coverage & ~old_coverage

summary = {
    "queries": limit,
    "V98_baseline": metrics(base_pred),
    "old_ce": metrics(old_ce_pred),
    "expanded_ce": metrics(new_ce_pred),
    "gain_vs_V98": int(
        (new_hit & ~base_hit).sum()
    ),
    "loss_vs_V98": int(
        (~new_hit & base_hit).sum()
    ),
    "old_coverage": float(old_coverage.mean()),
    "new_coverage": float(new_coverage.mean()),
    "new_gold_count": int(recovered.sum()),
    "new_gold_top10": int(
        (recovered & new_hit).sum()
    ),
    "computed_pairs": int(computed)
}

np.savez_compressed(
    S / f"results_{limit}.npz",
    indices=ix[:limit],
    gold=g,
    ids=ids[:limit],
    mask=m,
    cached=cached[:limit],
    scores=scores[:limit],
    anchor_scores=anchor[:limit],
    baseline=base_pred,
    predictions=new_ce_pred
)

(S / f"summary_{limit}.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n===== V118E-2 RECOVERY ANALYSIS =====")

old_gold_hit = (
    (ids[:limit] == g[:, None]) & cached[:limit]
).any(1)

all_gold_hit = (
    (ids[:limit] == g[:, None]) & m
).any(1)

additional_gold = all_gold_hit & ~old_gold_hit

ce_rank = np.full(limit, 9999, np.int32)

for i in range(limit):

    pos = np.flatnonzero(
        new_ce_pred[i] == g[i]
    )

    if len(pos):
        ce_rank[i] = int(pos[0]) + 1

for k in (10, 20, 30, 50, 100, 200, 300):

    print(
        "NEW GOLD TOP", k,
        int((additional_gold & (ce_rank <= k)).sum())
    )

print("BASELINE WRONG", int((~base_hit).sum()))

print(
    "CE RECOVERABLE",
    int((new_hit & ~base_hit).sum())
)

print(
    "CE RISK",
    int((~new_hit & base_hit).sum())
)

print(
    "V98 CE TOP10 ORACLE",
    float((base_hit | new_hit).mean())
)

print("\n===== V118E-2 FINAL RESULTS =====")
print(json.dumps(summary, indent=2))
print("ELAPSED", round(time.time() - started, 2))
print("V118E-2 FINISHED - NO HOLDOUT TUNING")
