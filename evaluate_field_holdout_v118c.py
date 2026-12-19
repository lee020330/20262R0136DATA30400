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
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--topk", type=int, default=100)
a = ap.parse_args()

started = time.time()

O = Path("outputs")
S = O / (
    "field_holdout_v118c_smoke"
    if a.smoke
    else "field_holdout_v118c"
)

S.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def textify(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return " ".join(map(textify, v))
    if isinstance(v, dict):
        return " ".join(map(textify, v.values()))
    return str(v)

rows = read("data/train_gold.json")
pids = read(O / "product_ids.json")

cat = {
    str(x["item_id"]): x
    for x in read("data/catalog.json")
}

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:
    ix = z["holdout_indices"].copy()
    tune = z["tune_indices"].copy()
    gold = z["gold"][ix].copy()

assert not np.intersect1d(ix, tune).size

vt = vi[ix]

path = (
    O / "dual_holdout_v71"
    / "20261127231946216912"
    / "predictions.npz"
)

with np.load(path) as z:

    lookup = {
        int(v): j
        for j, v in enumerate(z["indices"])
    }

    order = np.array([
        lookup[int(v)] for v in vt
    ])

    assert np.array_equal(
        z["gold"][order], gold
    )

    ids = z["V71"][order, :a.topk].copy()

assert np.array_equal(
    gold,
    np.array([
        mp[str(rows[int(i)]["item_id"])]
        for i in vt
    ])
)

assert (ids >= 0).all()
assert (ids < len(pids)).all()

limit = 8 if a.smoke else len(ix)

ix = ix[:limit]
vt = vt[:limit]
gold = gold[:limit]
ids = ids[:limit]

run = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

tok = AutoTokenizer.from_pretrained(
    run / "query_encoder",
    local_files_only=True
)

qm = AutoModel.from_pretrained(
    run / "query_encoder",
    local_files_only=True
).cuda().eval()

pm = AutoModel.from_pretrained(
    run / "product_encoder",
    local_files_only=True
).cuda().eval()

special_ids = torch.tensor(
    tok.all_special_ids,
    device="cuda"
)

def reviews(r):
    return [
        " ".join(
            str(x[k])
            for k in (
                "title", "summary", "text",
                "reviewText", "review_text", "body"
            )
            if x.get(k)
        )
        for x in r["reviews"]
    ]

fields = ["features"]
budgets = {"features": 256}

field_text = {
    "features": [
        textify(cat[str(p)].get("features"))
        for p in pids
    ]
}

print("ALIGNMENT PASSED")
print("HOLDOUT QUERIES", limit)
print("FEATURES ONLY")
print("GPU INFERENCE ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")

def prepare_query(row, n=512):

    rr = [
        " ".join(
            str(x[k])
            for k in (
                "title",
                "summary",
                "text",
                "reviewText",
                "review_text",
                "body"
            )
            if x.get(k)
        )
        for x in row["reviews"]
    ]

    parts = [
        tok.encode(
            t,
            add_special_tokens=False,
            truncation=True,
            max_length=n
        )
        for t in rr
    ]

    budget = (
        n - tok.num_special_tokens_to_add(
            pair=False
        )
    )

    sizes = [0] * len(parts)

    while budget:

        active = False

        for j, p in enumerate(parts):

            if sizes[j] < len(p) and budget:

                sizes[j] += 1
                budget -= 1
                active = True

        if not active:
            break

    tokens = [
        t
        for p, k in zip(parts, sizes)
        for t in p[:k]
    ]

    return tok.prepare_for_model(
        tokens,
        add_special_tokens=True,
        return_attention_mask=True,
        return_token_type_ids=True
    )


def token_mask(t):

    return (
        t["attention_mask"].bool()
        & ~torch.isin(
            t["input_ids"],
            special_ids
        )
    )

@torch.inference_mode()
def encode(model, t):

    t = {
        k: v.cuda()
        for k, v in t.items()
    }

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):

        h = model(**t).last_hidden_state

    return (
        F.normalize(h.float(), dim=-1),
        token_mask(t)
    )


@torch.inference_mode()
def query_embedding(i):

    t = tok.pad(
        [prepare_query(rows[int(i)])],
        padding=True,
        return_tensors="pt"
    )

    q, qm = encode(
        globals()["qm"], t
    )

    return q[0, qm[0]]

@torch.inference_mode()
def field_score(q, cc, field):

    scores = []
    presence = []

    for start in range(
        0, len(cc), a.batch
    ):

        sub = cc[start:start+a.batch]

        texts = [
            field_text[field][int(c)]
            for c in sub
        ]

        t = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=budgets[field],
            return_tensors="pt"
        )

        p, pmask = encode(pm, t)

        if len(q) == 0:

            value = torch.zeros(
                len(sub),
                device="cuda"
            )

        else:

            sim = torch.matmul(
                p, q.T
            )

            reverse = sim.amax(dim=-1)

            reverse = reverse.masked_fill(
                ~pmask, 0.0
            )

            value = (
                reverse.sum(dim=-1)
                / pmask.sum(dim=-1)
                .clamp_min(1)
            )

        scores.append(
            value.cpu().numpy()
        )

        presence.append(
            (
                pmask.any(dim=-1)
                & (len(q) > 0)
            ).cpu().numpy()
        )

    return (
        np.concatenate(scores),
        np.concatenate(presence)
    )



raw = np.zeros(
    (limit, a.topk, 1),
    dtype=np.float32
)

available = np.zeros(
    raw.shape,
    dtype=bool
)

done = np.zeros(limit, dtype=bool)

progress = S / "progress.npz"

if progress.exists():

    with np.load(progress) as z:

        assert np.array_equal(ix, z["indices"])
        assert np.array_equal(ids, z["ids"])

        raw[:] = z["scores"]
        available[:] = z["available"]
        done[:] = z["done"]

    print("RESUMED", int(done.sum()))

def checkpoint():

    tmp = S / "progress.tmp.npz"

    np.savez_compressed(
        tmp,
        indices=ix,
        ids=ids,
        scores=raw,
        available=available,
        done=done
    )

    for attempt in range(20):

        try:
            tmp.replace(progress)
            return

        except PermissionError:

            if attempt == 19:
                raise

            time.sleep(.5)

for j in tqdm(
    np.flatnonzero(~done),
    desc="V118C Features Late Interaction"
):

    q = query_embedding(vt[j])

    value, valid = field_score(
        q, ids[j], "features"
    )

    raw[j, :, 0] = value
    available[j, :, 0] = valid
    done[j] = True

    if done.sum() % 25 == 0:
        checkpoint()

checkpoint()

assert done.all()
assert np.isfinite(raw).all()

np.savez_compressed(
    S / "field_scores.npz",
    indices=ix,
    global_indices=vt,
    ids=ids,
    gold=gold,
    scores=raw,
    available=available,
    fields=np.asarray(fields)
)

print("FIELD SCORES SAVED")

source_ids = ids.copy()
source_scores = raw[:, :, 0].copy()
source_valid = available[:, :, 0].copy()

with np.load(
    O / "attribute_holdout_v118b/fixed_holdout.npz"
) as z:

    assert np.array_equal(
        z["indices"][:limit], ix
    )

    assert np.array_equal(
        z["gold"][:limit], gold
    )

    ids = z["ids"][:limit].copy()
    mask = z["mask"][:limit].astype(bool)
    anchor = z["scores"][:limit].copy()

cfg = read(O / "late_fusion_v92/best.json")

assert cfg["anchor"] == "V82"
assert cfg["method"] == "rrf"
assert cfg["signal"] == "V90_features"
assert cfg["k"] == 10
assert cfg["weight"] == .25

def score_ranks(scores, valid):

    order = np.argsort(
        -np.where(valid, scores, -np.inf),
        axis=1,
        kind="stable"
    )

    ranks = np.argsort(order, axis=1) + 1

    return np.where(valid, ranks, np.inf)

def ranking(scores):

    order = np.argsort(
        -np.where(mask, scores, -np.inf),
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
    }

source_ranks = score_ranks(
    source_scores,
    source_valid & np.isfinite(source_scores)
)

late_rank = np.full(
    ids.shape,
    np.inf,
    dtype=np.float32
)

for i in range(limit):

    lookup = {
        int(p): float(r)
        for p, r in zip(
            source_ids[i], source_ranks[i]
        )
        if np.isfinite(r)
    }

    for j in np.flatnonzero(mask[i]):

        late_rank[i, j] = lookup.get(
            int(ids[i, j]), np.inf
        )

anchor_rank = score_ranks(anchor, mask)

k = cfg["k"]

score = (
    k / (k + anchor_rank)
    + cfg["weight"] * k / (k + late_rank)
)

base = ranking(anchor)
pred = ranking(score)

base_hit = hits(base)
h = hits(pred)

result = {
    "config": cfg,
    "V82_holdout": metrics(base),
    "V92_holdout": metrics(pred),
    "gain": int((h & ~base_hit).sum()),
    "loss": int((~h & base_hit).sum()),
    "signal_coverage": float(
        np.isfinite(late_rank[mask]).mean()
    )
}

np.savez_compressed(
    S / "fixed_holdout.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    scores=np.where(mask, score, -np.inf),
    predictions=pred
)

np.savez_compressed(
    S / "late_ranks.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    V90_features=late_rank
)

(S / "summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== V118C FINAL =====")
print("V82 HOLDOUT", result["V82_holdout"])
print("V92 HOLDOUT", result["V92_holdout"])
print("GAIN", result["gain"])
print("LOSS", result["loss"])
print("SIGNAL COVERAGE", result["signal_coverage"])
print("ELAPSED", time.time()-started)
print("OUTPUT", S)
print("V118C FINISHED - NO HOLDOUT TUNING")
