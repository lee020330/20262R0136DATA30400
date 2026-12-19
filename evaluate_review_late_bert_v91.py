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
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--eval-queries", type=int, default=100)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--topk", type=int, default=100)
ap.add_argument("--run-name", required=True)
a = ap.parse_args()

root = Path(__file__).resolve().parent
O = root / "outputs"

S = O / (
    "review_late_bert_v91_smoke"
    if a.smoke else "review_late_bert_v91"
) / datetime.now().strftime("%Y%m%d%H%M%S%f")

S.mkdir(parents=True, exist_ok=False)

assert torch.cuda.is_available()
assert 10 <= a.topk <= 300
assert a.batch > 0

def read(p):
    return json.loads(
        p.read_text(encoding="utf-8-sig")
    )

run = O / "retriever_dual_v71" / a.run_name

rows = read(root / "data/train_gold.json")
pids = read(O / "product_ids.json")

split = read(O / "data_split.json")
va = np.asarray(split["val_indices"])

cat = {
    str(x["item_id"]): x
    for x in read(root / "data/catalog.json")
}

assert set(cat) == set(map(str, pids))

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:

    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    vg = z["gold"].copy()

assert not np.intersect1d(tune, hold).size

assert np.array_equal(
    vg,
    [
        mp[str(rows[int(i)]["item_id"])]
        for i in va
    ]
)

with np.load(
    run / "tune_predictions.npz"
) as z:

    lookup = {
        int(v): j
        for j, v in enumerate(z["indices"])
    }

    order = [
        lookup[int(v)]
        for v in va[tune]
    ]

    assert np.array_equal(
        z["gold"][order],
        vg[tune]
    )

    pred = z["after"][order].copy()

limit = min(
    8 if a.smoke else a.eval_queries,
    len(tune)
)

ix = tune[:limit]
vt = va[ix]
gold = vg[ix]
ids = pred[:limit, :a.topk]

assert np.all(ids >= 0)
assert np.all(ids < len(pids))

assert all(
    len(np.unique(r)) == len(r)
    for r in ids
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

def textify(v):
    if v is None:
        return ""

    if isinstance(v, list):
        return " ".join(map(textify, v))

    if isinstance(v, dict):
        return " ".join(
            map(textify, v.values())
        )

    return str(v)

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

fields = [
    "title",
    "store",
    "features",
    "description"
]

budgets = {
    "title": 96,
    "store": 48,
    "features": 256,
    "description": 256
}

print("BUILDING PRODUCT FIELDS", flush=True)

field_text = {
    f: [
        textify(cat[str(p)].get(f))
        for p in pids
    ]
    for f in fields
}

def metrics(p):

    return {
        f"R{k}": float(
            (p[:, :k] == gold[:, None])
            .any(1).mean()
        )
        for k in (1, 5, 10, 20, 50, 100)
        if k <= p.shape[1]
    }

base = metrics(ids)

print("V71 BASE", base, flush=True)

if limit == 1000 and a.topk == 100:

    assert abs(
        base["R10"] - 0.616
    ) < 1e-6

base_hit = (
    ids[:, :10] == gold[:, None]
).any(1)

raw = np.zeros(
    (len(ids), a.topk, len(fields)),
    dtype=np.float32
)

available = np.zeros(
    raw.shape,
    dtype=bool
)


@torch.inference_mode()
def query_embedding(i):

    row = rows[int(i)]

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
        if isinstance(x, dict)
    ]

    rr = [r for r in rr if r.strip()][:5]

    if not rr:
        rr = [""]

    t = tok(
        rr,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    q, qmask = encode(qm, t)

    return [
        q[j, qmask[j]]
        for j in range(len(rr))
        if qmask[j].any().item()
    ]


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

        values = []

        for review in q:

            sim = torch.matmul(
                p, review.T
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

            values.append(value)

        if values:

            v = torch.stack(
                values, dim=-1
            )

            value = (
                0.5 * v.mean(dim=-1)
                + 0.5 * v.max(dim=-1).values
            )

        else:

            value = torch.zeros(
                len(sub),
                device="cuda"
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


for j in tqdm(
    range(limit),
    desc="V91 Review-wise Late Interaction"
):

    q = query_embedding(vt[j])

    for f, field in enumerate(fields):

        z, valid = field_score(
            q, ids[j], field
        )

        raw[j, :, f] = z
        available[j, :, f] = valid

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

print("FIELD SCORES SAVED", flush=True)

def ranks(x):

    order = np.argsort(
        -x,
        axis=1,
        kind="stable"
    )

    return np.argsort(
        order, axis=1
    ) + 1

def ranking(x):

    order = np.argsort(
        -x,
        axis=1,
        kind="stable"
    )

    return np.take_along_axis(
        ids, order, axis=1
    )

base_rank = np.broadcast_to(
    np.arange(1, a.topk+1),
    ids.shape
)

records = []
best = None

def trial(score, config):

    global best

    p = ranking(score)
    m = metrics(p)

    hit = (
        p[:, :10] == gold[:, None]
    ).any(1)

    info = {
        **config,
        **m,
        "gain": int(
            (hit & ~base_hit).sum()
        ),
        "loss": int(
            (~hit & base_hit).sum()
        )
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
            p.copy(),
            score.copy()
        )

        print(
            "NEW BEST",
            info,
            flush=True
        )

trial(
    -base_rank.astype(float),
    {"method": "V71"}
)

weights = {
    "equal": (1, 1, 1, 1),
    "title": (4, 1, 1, 1),
    "title_features": (4, 1, 2, 1),
    "title_strong": (6, 1, 2, 1),
    "no_description": (4, 1, 2, 0),
    "title_only": (1, 0, 0, 0),
    "features_only": (0, 0, 1, 0),
    "description_only": (0, 0, 0, 1),
    "store_only": (0, 1, 0, 0)
}

signals = {}

for name, weight in weights.items():

    w = np.asarray(
        weight,
        dtype=np.float32
    )[None, None, :]

    valid_w = w * available

    den = valid_w.sum(axis=-1)

    signal = (
        (raw * valid_w).sum(axis=-1)
        / np.maximum(den, 1e-6)
    )

    signal = np.where(
        den > 0,
        signal,
        -np.inf
    )

    signals[name] = signal

    print(
        "FIELD ONLY",
        name,
        metrics(ranking(signal)),
        flush=True
    )

    sr = ranks(signal)

    for k in (10, 30, 60):

        for weight in (
            0.1, 0.25, 0.5, 1.0
        ):

            score = (
                1 / (k + base_rank)
                + weight * np.where(
                    np.isfinite(signal),
                    1 / (k + sr),
                    0.0
                )
            )

            trial(
                score,
                {
                    "method": "field_rrf",
                    "signal": name,
                    "k": k,
                    "weight": weight
                }
            )

_, info, pred, score = best

np.savez_compressed(
    S / "best_tune.npz",
    indices=ix,
    global_indices=vt,
    ids=ids,
    gold=gold,
    scores=score,
    predictions=pred
)

(S / "best.json").write_text(
    json.dumps(info, indent=2),
    encoding="utf-8"
)

(S / "trials.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n===== V91 TOP 10 =====")

for r in sorted(
    records,
    key=lambda x: (
        -x["R10"],
        -x["R5"],
        -x["R1"]
    )
)[:10]:

    print(r)

print("TOTAL TRIALS", len(records))
print("V91 BEST", info)
print("OUTPUT", S)
print("V91 FINISHED - TUNE ONLY")
