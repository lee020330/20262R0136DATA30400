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
from pathlib import Path
import numpy as np

started = time.time()

O = Path("outputs")
S = O / "attribute_holdout_v118b"
S.mkdir(parents=True, exist_ok=True)

with np.load(
    O / "ranking_holdout_v77/fixed_holdout.npz"
) as z:

    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()

    reference = z["scores"].copy()
    reference_pred = z["predictions"].copy()

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:

    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()

    assert np.array_equal(ix, hold)
    assert np.array_equal(gold, z["gold"][ix])

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

assert not np.intersect1d(ix, tune).size
assert len(ix) == 1000
assert len(np.unique(ix)) == len(ix)
assert ids.shape == mask.shape == reference.shape
assert np.isfinite(reference[mask]).all()

cfg = json.loads(
    (O / "attribute_rank_v82/best.json").read_text(
        encoding="utf-8-sig"
    )
)

assert cfg["anchor"] == "V75"
assert cfg["method"] == "attribute_group"
assert cfg["title"] == 0.0
assert cfg["exact"] == 0.1
assert cfg["reviews"] == 0.3
assert cfg["lexical"] == 0.3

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
    ).any(axis=1)

def metrics(pred):

    return {
        f"R{k}": float(hits(pred, k).mean())
        for k in (1, 5, 10, 20, 50, 100)
        if k <= pred.shape[1]
    }

assert np.array_equal(
    ranking(reference)[:, :10],
    reference_pred
)

reference_hit = hits(reference_pred)

print("ALIGNMENT PASSED")
print("HOLDOUT QUERIES", len(ix))
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")
print("FIXED CONFIG", cfg)

import re
import html
import math
from collections import Counter
from functools import lru_cache
from tqdm import tqdm
from scipy.stats import rankdata

ROOT = Path(".")

def read(p):
    return json.loads(
        p.read_text(encoding="utf-8-sig")
    )

rows = read(ROOT/"data/train_gold.json")

catalog = {
    x["item_id"]:x
    for x in read(ROOT/"data/catalog.json")
}

pids = read(O/"product_ids.json")

assert len(pids)==len(catalog)
assert len(set(pids))==len(pids)

assert np.array_equal(
    np.array([
        pids[int(g)] for g in gold
    ]),
    np.array([
        rows[int(vi[i])]["item_id"]
        for i in ix
    ])
)

def text(x):
    if isinstance(x,list):
        return " ".join(map(text,x))

    return re.sub(
        r"\s+"," ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip().lower()

stop = set("""
a an the and or of to in on for with is are
was were this that these those it its i my
me we our you your he she they them be been
as at by from but not very really just
have has had do does did can could would
should product item good great nice love
like use used using one get got bought
buy purchase works work well
""".split())

def tokens(x):
    return re.findall(
        r"[a-z0-9]+(?:[.-][a-z0-9]+)*",
        x.lower()
    )

def words(x):
    return {
        t for t in tokens(x)
        if t not in stop and len(t)>1
    }

def bigrams(x):
    t = tokens(x)
    return set(zip(t,t[1:]))

def models(x):
    result = set()

    for t in tokens(x):
        z = re.sub(r"[^a-z0-9]","",t)

        if (
            len(z)>=4
            and re.search(r"[a-z]",z)
            and re.search(r"\d",z)
        ):
            result.add(z)

    return result

units = (
    r"gb|tb|mb|mah|wh|kw|watts?|w|volts?|v|"
    r"hz|khz|mhz|ghz|inch(?:es)?|in|"
    r"cm|mm|meters?|kg|grams?|lbs?|"
    r"oz|ml|liters?|mp|fps"
)

def specifications(x):
    result = set()

    for value,unit in re.findall(
        rf"(?<![a-z0-9])(\d+(?:\.\d+)?)"
        rf"\s*({units})(?![a-z])",
        x.lower()
    ):
        unit = {
            "inches":"inch",
            "in":"inch",
            "watts":"w",
            "watt":"w",
            "volts":"v",
            "volt":"v",
            "lbs":"lb",
            "liters":"liter",
            "grams":"gram",
            "meters":"meter"
        }.get(unit,unit)

        result.add((float(value),unit))

    return result

print("BUILDING CATALOG IDF",flush=True)

df = Counter()

for pid in tqdm(pids,desc="Catalog IDF"):
    p = catalog[pid]

    content = " ".join(
        text(p.get(k))
        for k in ("title","store","features")
    )

    df.update(words(content))

N = len(pids)

@lru_cache(maxsize=200000)
def idf(w):
    return math.log(
        (N+1)/(df.get(w,0)+1)
    )+1

def coverage(q,p):
    return len(q&p)/max(1,len(q))

def weighted_coverage(q,p):
    return sum(
        idf(w) for w in q&p
    )/max(
        1e-9,sum(idf(w) for w in q)
    )

def spec_conflict(q,p):
    if not q or not p:
        return 0.

    common_units = {
        u for _,u in q
    } & {
        u for _,u in p
    }

    if not common_units:
        return 0.

    conflicts = 0

    for u in common_units:
        qv = {
            v for v,unit in q if unit==u
        }

        pv = {
            v for v,unit in p if unit==u
        }

        if not qv&pv:
            conflicts += 1

    return conflicts/len(common_units)

@lru_cache(maxsize=10000)
def product_data(c):
    p = catalog[pids[int(c)]]

    title = text(p.get("title"))
    store = text(p.get("store"))
    feat = text(p.get("features"))
    desc = text(p.get("description"))

    short = " ".join(
        (title,store,feat)
    )

    full = " ".join(
        (title,store,feat,desc)
    )

    return {
        "title":words(title),
        "store":words(store),
        "features":words(feat),
        "full":words(full),
        "bigram":bigrams(short),
        "models":models(short),
        "specs":specifications(short)
    }

names = [
    "title_coverage",
    "title_idf",
    "query_title_idf",
    "feature_idf",
    "full_idf",
    "bigram_coverage",
    "model_match",
    "model_count",
    "spec_match",
    "spec_count",
    "spec_consistency",
    "store_coverage",
    "review_title_max",
    "review_title_mean",
    "review_full_max",
    "review_full_mean"
]

features = {
    n:np.zeros(ids.shape,np.float32)
    for n in names
}

for i in tqdm(
    range(len(ids)),
    desc="Attribute matching"
):
    row = rows[int(vi[ix[i]])]

    reviews = [
        text(r.get("text",""))
        for r in row["reviews"]
        if isinstance(r,dict)
    ]

    reviews = [
        r for r in reviews if r
    ][:5] or [""]

    joint = " ".join(reviews)

    qw = words(joint)
    qb = bigrams(joint)
    qm = models(joint)
    qs = specifications(joint)

    rw = [
        words(r) for r in reviews
    ]

    for j in np.flatnonzero(mask[i]):

        p = product_data(int(ids[i,j]))

        rt = [
            weighted_coverage(
                p["title"],r
            )
            for r in rw
        ]

        rf = [
            weighted_coverage(
                r,p["full"]
            )
            for r in rw
        ]

        values = {
            "title_coverage":
                coverage(p["title"],qw),

            "title_idf":
                weighted_coverage(
                    p["title"],qw
                ),

            "query_title_idf":
                weighted_coverage(
                    qw,p["title"]
                ),

            "feature_idf":
                weighted_coverage(
                    qw,p["features"]
                ),

            "full_idf":
                weighted_coverage(
                    qw,p["full"]
                ),

            "bigram_coverage":
                coverage(
                    qb,p["bigram"]
                ),

            "model_match":
                coverage(qm,p["models"]),

            "model_count":
                len(qm&p["models"]),

            "spec_match":
                coverage(qs,p["specs"]),

            "spec_count":
                len(qs&p["specs"]),

            "spec_consistency":
                -spec_conflict(
                    qs,p["specs"]
                ),

            "store_coverage":
                coverage(p["store"],qw),

            "review_title_max":
                max(rt),

            "review_title_mean":
                np.mean(rt),

            "review_full_max":
                max(rf),

            "review_full_mean":
                np.mean(rf)
        }

        for name,value in values.items():
            features[name][i,j] = value

for name,value in features.items():
    assert np.isfinite(value).all()

np.savez_compressed(
    S/"attribute_features.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    **features
)

print("FEATURES SAVED",flush=True)


def relative_rank(values):
    result = np.full(
        ids.shape,np.inf,np.float64
    )

    for i in range(len(ids)):
        jj = np.flatnonzero(mask[i])
        v = values[i,jj]

        if len(v)==0:
            continue

        if np.ptp(v)<1e-9:
            continue

        result[i,jj] = rankdata(
            -v,method="average"
        )

    return result

ranks = {
    name:relative_rank(value)
    for name,value in features.items()
}


groups = {
    "title":[
        "title_coverage",
        "title_idf",
        "query_title_idf"
    ],
    "exact":[
        "model_match",
        "model_count",
        "spec_match",
        "spec_count",
        "spec_consistency"
    ],
    "reviews":[
        "review_title_max",
        "review_title_mean",
        "review_full_max",
        "review_full_mean"
    ],
    "lexical":[
        "title_idf",
        "bigram_coverage",
        "feature_idf",
        "full_idf"
    ]
}

gr = {
    n:np.mean(
        [
            1/(30+ranks[k])
            for k in keys
        ],
        axis=0
    )
    for n,keys in groups.items()
}



score = (
    np.where(mask, reference, 0)
    + cfg["title"] * gr["title"]
    + cfg["exact"] * gr["exact"]
    + cfg["reviews"] * gr["reviews"]
    + cfg["lexical"] * gr["lexical"]
)

pred = ranking(score)
h = hits(pred)

result = {
    "config": cfg,
    "V75_holdout": metrics(ranking(reference)),
    "V82_holdout": metrics(pred),
    "gain": int((h & ~reference_hit).sum()),
    "loss": int((~h & reference_hit).sum()),
    "changed_queries": int(
        (pred[:, :10] != reference_pred).any(1).sum()
    )
}

assert np.array_equal(
    np.sort(pred, axis=1),
    np.sort(np.where(mask, ids, -1), axis=1)
)

np.savez_compressed(
    S / "fixed_holdout.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    scores=np.where(mask, score, -np.inf),
    predictions=pred
)

(S / "summary.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n===== V118B FINAL =====")
print("V75 HOLDOUT", result["V75_holdout"])
print("V82 HOLDOUT", result["V82_holdout"])
print("GAIN", result["gain"])
print("LOSS", result["loss"])
print("CHANGED QUERIES", result["changed_queries"])
print("ELAPSED", round(time.time()-started, 2))
print("OUTPUT", S)
print("V118B FINISHED - NO HOLDOUT TUNING")
