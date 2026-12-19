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
import time
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from tqdm.auto import tqdm

started = time.time()

O = Path("outputs")
S = O / "bm25f_v111"
S.mkdir(exist_ok=True)

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

rows = read("data/train_gold.json")
catalog = read("data/catalog.json")
pids = read(O / "product_ids.json")
split = read(O / "data_split.json")

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

cat = {
    str(x["item_id"]): x
    for x in catalog
}

assert len(cat) == len(pids)
assert set(cat) == set(mp)

vi = np.asarray(split["val_indices"])

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:
    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    gold = z["gold"][tune].copy()

assert not np.intersect1d(tune, hold).size

ix = vi[tune]

assert np.array_equal(
    gold,
    [mp[str(rows[i]["item_id"])] for i in ix]
)

fields = [
    "title",
    "features",
    "description",
    "store"
]

def textify(x):
    if x is None:
        return ""
    if isinstance(x, list):
        return " ".join(map(textify, x))
    if isinstance(x, dict):
        return " ".join(map(textify, x.values()))
    return str(x)

def tokenize(text):
    return re.findall(
        r"[a-z0-9]+",
        str(text).lower()
    )

docs = {
    f: [
        textify(cat[str(p)].get(f))
        for p in pids
    ]
    for f in fields
}

queries = [
    " ".join(
        textify(r.get("text", ""))
        for r in rows[i]["reviews"]
    )
    for i in ix
]

print("PRODUCTS", len(pids))
print("QUERIES", len(queries))
print("CPU ONLY")
print("NO TRAINING")
print("TUNE ONLY")

print("BUILDING SHARED VOCABULARY")

vec = CountVectorizer(
    tokenizer=tokenize,
    token_pattern=None,
    lowercase=False,
    dtype=np.float32,
    min_df=1
)

vec.fit(
    " ".join(docs[f][i] for f in fields)
    for i in range(len(pids))
)

print("VOCABULARY", len(vec.vocabulary_))

matrices = {}
lengths = {}

for f in fields:

    x = vec.transform(docs[f]).tocsr()

    matrices[f] = x

    lengths[f] = np.asarray(
        x.sum(axis=1)
    ).ravel()

    print(
        "FIELD", f,
        "SHAPE", x.shape,
        "NNZ", x.nnz,
        "AVG LENGTH", lengths[f].mean(),
        flush=True
    )

Q = vec.transform(queries).tocsr()

all_terms = matrices["title"].copy()

for f in fields[1:]:
    all_terms = all_terms + matrices[f]

df = np.asarray(
    all_terms.getnnz(axis=0)
).ravel()

idf = np.log1p(
    (len(pids) - df + .5) / (df + .5)
).astype(np.float32)

del all_terms

def metrics(pred):
    return {
        f"R{k}": float(
            (
                pred[:, :k] == gold[:, None]
            ).any(1).mean()
        )
        for k in (1, 5, 10, 20, 50, 100, 200, 300)
    }

with np.load(
    O / "expanded_fusion_v98/best_tune.npz"
) as z:

    assert np.array_equal(z["indices"], tune)
    assert np.array_equal(z["gold"], gold)

    old_ids = z["ids"]
    old_mask = z["mask"].astype(bool)
    old_scores = z["scores"]

    order = np.argsort(
        -np.where(old_mask, old_scores, -np.inf),
        axis=1,
        kind="stable"
    )

    base = np.take_along_axis(
        old_ids, order, axis=1
    )

    base = np.where(
        np.take_along_axis(old_mask, order, axis=1),
        base,
        -1
    )

base_hit = (
    base[:, :10] == gold[:, None]
).any(1)

base_pool_hit = (
    base == gold[:, None]
).any(1)

assert abs(base_hit.mean() - .719) < 1e-6

print("V98 R10", base_hit.mean())
print("V98 COVERAGE", base_pool_hit.mean())

def normalize_fields(b):

    result = {}

    for f in fields:

        length = lengths[f]

        avg = max(
            float(length.mean()), 1e-6
        )

        denom = (
            1 - b + b * length / avg
        )

        scale = (
            1 / np.maximum(denom, 1e-6)
        ).astype(np.float32)

        result[f] = matrices[f].multiply(
            scale[:, None]
        ).tocsr()

    return result

def bm25f_index(norm, weights, k1):

    mat = None

    for f, w in zip(fields, weights):

        if w == 0:
            continue

        part = norm[f] * np.float32(w)

        mat = part if mat is None else mat + part

    mat = mat.tocsr()

    mat.data = (
        (k1 + 1) * mat.data
        / (k1 + mat.data)
    ).astype(np.float32)

    mat.data *= idf[mat.indices]

    return mat

def search(index, query_mode):

    q = Q.copy()

    if query_mode == "binary":
        q.data[:] = 1

    elif query_mode == "log":
        q.data = np.log1p(q.data)

    elif query_mode == "sqrt":
        q.data = np.sqrt(q.data)

    preds = np.empty(
        (len(gold), 300),
        dtype=np.int32
    )

    values = np.empty(
        (len(gold), 300),
        dtype=np.float32
    )

    T = index.T.tocsr()

    for j in range(0, len(gold), 32):

        ss = (
            q[j:j+32] @ T
        ).toarray()

        for r, v in enumerate(ss):

            threshold = np.partition(v, -300)[-300]

            above = np.flatnonzero(v > threshold)

            ties = np.flatnonzero(v == threshold)

            top = np.concatenate([
                above,
                ties[:300-len(above)]
            ])

            order = np.lexsort((top, -v[top]))

            top = top[order]

            preds[j+r] = top

            values[j+r] = v[top]

    return preds, values

weight_configs = [
    ("equal", (1., 1., 1., 1.)),
    ("title2", (2., 1., 1., .5)),
    ("title4", (4., 1., .5, .5)),
    ("title6", (6., 1., .5, .5)),
    ("title_features", (3., 2., .5, .5)),
    ("feature_strong", (2., 4., .5, .5)),
    ("no_description", (3., 2., 0., .5)),
    ("title_only", (1., 0., 0., 0.))
]

records = []
best = None
best_cov = None

for b in (.3, .75):

    print("NORMALIZATION B", b, flush=True)

    norm = normalize_fields(b)

    for name, weights in tqdm(
        weight_configs,
        desc=f"BM25F b={b}"
    ):

        for k1 in (.6, 1.2, 2.):

            index = bm25f_index(
                norm, weights, k1
            )

            for qm in ("log", "binary"):

                pred, score = search(index, qm)

                hit10 = (
                    pred[:, :10] == gold[:, None]
                ).any(1)

                hit300 = (
                    pred == gold[:, None]
                ).any(1)

                info = {
                    "name": name,
                    "weights": weights,
                    "b": b,
                    "k1": k1,
                    "query_mode": qm,
                    **metrics(pred),
                    "recover_v98": int(
                        (hit10 & ~base_hit).sum()
                    ),
                    "new_outside_v98_pool": int(
                        (hit300 & ~base_pool_hit).sum()
                    ),
                    "oracle_with_v98": float(
                        (hit10 | base_hit).mean()
                    )
                }

                records.append(info)

                key = (
                    info["R10"],
                    info["R100"],
                    info["R300"]
                )

                if best is None or key > best[0]:

                    best = (
                        key,
                        info.copy(),
                        pred.copy(),
                        score.copy()
                    )

                    print(
                        "NEW BEST R10",
                        info,
                        flush=True
                    )

                covkey = (
                    info["new_outside_v98_pool"],
                    info["R300"],
                    info["R10"]
                )

                if best_cov is None or covkey > best_cov[0]:

                    best_cov = (
                        covkey,
                        info.copy(),
                        pred.copy(),
                        score.copy()
                    )

            del index

    del norm

_, info, pred, score = best

np.savez_compressed(
    S / "best_tune.npz",
    indices=tune,
    global_indices=ix,
    gold=gold,
    predictions=pred,
    scores=score
)

_, covinfo, covpred, covscore = best_cov

np.savez_compressed(
    S / "best_coverage_tune.npz",
    indices=tune,
    global_indices=ix,
    gold=gold,
    predictions=covpred,
    scores=covscore
)

(S / "best.json").write_text(
    json.dumps(info, indent=2),
    encoding="utf-8"
)

(S / "best_coverage.json").write_text(
    json.dumps(covinfo, indent=2),
    encoding="utf-8"
)

(S / "trials.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n===== V111 TOP 10 =====")

for r in sorted(
    records,
    key=lambda x: (
        -x["R10"],
        -x["R100"],
        -x["R300"]
    )
)[:10]:
    print(r)

print("\n===== V111 FINAL =====")
print("V111 BEST R10", info)
print("V111 BEST COVERAGE", covinfo)
print("TOTAL TRIALS", len(records))
print("ELAPSED", time.time() - started)
print("OUTPUT", S)
print("V111 FINISHED - TUNE ONLY")
