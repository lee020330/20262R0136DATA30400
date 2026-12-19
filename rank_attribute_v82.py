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
S = O / "attribute_rank_v82"
S.mkdir(exist_ok=True)

with np.load(O/"hybrid_ce_v74/results_1000.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    ce = z["scores"].copy()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    tune = z["tune_indices"]
    hold = z["holdout_indices"]
    assert np.array_equal(ix, tune)
    assert np.array_equal(gold, z["gold"][ix])

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

assert not np.intersect1d(ix, hold).size
assert np.isfinite(ce[mask]).all()

with np.load(O/"reviewwise_score_v26/validation_results.npz") as z:
    base = z["predictions"][ix].copy()
    assert np.array_equal(gold, z["gold"][ix])

def aligned(path, key):
    with np.load(O/path) as z:
        indices = z["indices"]
        assert len(np.unique(indices)) == len(indices)
        lookup = {
            int(v): j for j,v in enumerate(indices)
        }
        order = [lookup[int(v)] for v in vi[ix]]
        assert np.array_equal(z["gold"][order], gold)
        return z[key][order].copy()

bert = aligned(
    "retriever_dual_v71/20261127231946216912/tune_predictions.npz",
    "after"
)

bert66 = aligned(
    "retriever_balanced_v66/20261127231121179859/best_tune.npz",
    "after"
)

tfidf = aligned(
    "tfidf_wordchar_v58/best_tune.npz",
    "predictions"
)

with np.load(O/"hybrid_retrieval_v73/top100_free_tune.npz") as z:
    assert np.array_equal(z["indices"], ix)
    assert np.array_equal(z["gold"], gold)
    hybrid = z["ids"].copy()

def ranking(scores):
    order = np.argsort(
        -np.where(mask,scores,-np.inf),
        axis=1,
        kind="stable"
    )
    pred = np.take_along_axis(ids,order,axis=1)
    valid = np.take_along_axis(mask,order,axis=1)
    return np.where(valid,pred,-1)

def hits(pred,k=10):
    return (pred[:,:k]==gold[:,None]).any(1)

def metrics(pred):
    return {
        f"R{k}":float(hits(pred,k).mean())
        for k in (1,5,10,20,50,100)
        if k<=pred.shape[1]
    }

base_hit = hits(base)

def report(name,pred):
    h = hits(pred)
    print(
        name,metrics(pred),
        "gain",int((h&~base_hit).sum()),
        "loss",int((~h&base_hit).sum()),
        flush=True
    )

report("V26 BASELINE",base)
report("V74 CE ONLY",ranking(ce))
report("V71 BERT",bert)
report("V58 TFIDF",tfidf)

def ranks_from_list(rows):
    result = np.full(ids.shape,np.inf,np.float32)

    for i in range(len(ids)):
        lookup = {}
        for r,p in enumerate(rows[i],1):
            if int(p)>=0:
                lookup.setdefault(int(p),r)

        for j in np.flatnonzero(mask[i]):
            result[i,j] = lookup.get(
                int(ids[i,j]),np.inf
            )

    return result

def ranks_from_scores(scores):
    order = np.argsort(
        -np.where(mask,scores,-np.inf),
        axis=1,kind="stable"
    )
    ranks = np.argsort(order,axis=1)+1
    return np.where(mask,ranks,np.inf)

r_ce = ranks_from_scores(ce)
r_bert = ranks_from_list(bert)
r_bert66 = ranks_from_list(bert66)
r_tfidf = ranks_from_list(tfidf)
r_base = ranks_from_list(base)
r_hybrid = ranks_from_list(hybrid)

def norm_ce():
    result = np.zeros_like(ce)

    for i in range(len(ce)):
        valid = mask[i]
        v = ce[i,valid]
        result[i,valid] = (
            (v-v.mean()) / max(v.std(),1e-6)
        )

    return result

ce_norm = norm_ce()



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

with np.load(
    O/"ranking_fusion_v75/best_tune.npz"
) as z:
    assert np.array_equal(z["indices"],ix)
    assert np.array_equal(z["ids"],ids)
    assert np.array_equal(z["mask"],mask)
    assert np.array_equal(z["gold"],gold)

    reference = z["scores"].copy()
    reference_pred = z["predictions"].copy()

assert np.array_equal(
    ranking(reference)[:,:10],
    reference_pred
)

reference_hit = hits(reference_pred)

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

for name,value in features.items():
    report(
        "ATTRIBUTE "+name,
        ranking(value)
    )

anchors = {
    "V75":np.where(mask,reference,0)
}

v80path = O/"ranking_fusion_v80a/best_tune.npz"

if v80path.exists():
    with np.load(v80path) as z:
        assert np.array_equal(z["indices"],ix)
        assert np.array_equal(z["ids"],ids)
        assert np.array_equal(z["mask"],mask)
        assert np.array_equal(z["gold"],gold)

        anchors["V80A"] = np.where(
            mask,z["scores"],0
        )
else:
    print(
        "V80A NOT FOUND - USING V75 ONLY",
        flush=True
    )

records = []
best = None

def trial(score,config):
    global best

    pred = ranking(score)
    h = hits(pred)

    info = {
        **config,
        **metrics(pred),
        "gain":int(
            (h&~reference_hit).sum()
        ),
        "loss":int(
            (~h&reference_hit).sum()
        )
    }

    records.append(info)

    value = (
        info["R10"],
        info["R5"],
        info["R1"]
    )

    if best is None or value>best[0]:
        best = (
            value,info.copy(),
            pred.copy(),score.copy()
        )

        print(
            "NEW BEST",info,
            flush=True
        )

for anchor,score in anchors.items():

    trial(score,{"anchor":anchor})

    for name,r in ranks.items():

        for w in (
            .025,.05,.1,.2,.35,.5,1.
        ):

            trial(
                score+w/(30+r),
                {
                    "anchor":anchor,
                    "feature":name,
                    "weight":w
                }
            )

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

    for wt,we,wr,wl in product(
        (0.,.1,.3,.5),
        (0.,.1,.3,.5),
        (0.,.1,.3),
        (0.,.1,.3)
    ):

        trial(
            score
            +wt*gr["title"]
            +we*gr["exact"]
            +wr*gr["reviews"]
            +wl*gr["lexical"],
            {
                "anchor":anchor,
                "method":"attribute_group",
                "title":wt,
                "exact":we,
                "reviews":wr,
                "lexical":wl
            }
        )

_,info,pred,score = best

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    scores=np.where(mask,score,-np.inf),
    predictions=pred
)

(S/"best.json").write_text(
    json.dumps(info,indent=2),
    encoding="utf-8"
)

(S/"trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

print("\n===== V82 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x["R10"],
        -x["R5"],
        -x["R1"]
    )
)[:15]:
    print(r)

print("TOTAL TRIALS",len(records))
print("V82 BEST",info)
print("V82 FINISHED - TUNE ONLY")
