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
S = O / "sparse_holdout_v118d2"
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
    gold = z["gold"][hold].copy()

assert not np.intersect1d(tune, hold).size

ix = vi[hold]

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
print("HOLDOUT - NO PARAMETER SEARCH")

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
    O / "expanded_fusion_holdout_v118f/fixed_holdout.npz"
) as z:

    assert np.array_equal(z["indices"], hold)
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

assert abs(base_hit.mean() - .711) < 1e-6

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


def topk(v):
    threshold = np.partition(v, -K)[-K]
    above = np.flatnonzero(v > threshold)
    ties = np.flatnonzero(v == threshold)

    top = np.concatenate([
        above,
        ties[:K-len(above)]
    ])

    order = np.lexsort((top, -v[top]))
    top = top[order]

    return top, v[top]


def build(docs, analyzer, ngram, binary=False):

    kwargs = dict(
        analyzer=analyzer,
        ngram_range=ngram,
        min_df=2,
        max_features=250000,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=not binary,
        binary=binary,
        norm="l2",
        dtype=np.float32
    )

    if analyzer == "word":
        kwargs["token_pattern"] = r"(?u)\b\w+\b"

    vec = TfidfVectorizer(**kwargs)

    D = vec.fit_transform(docs)
    Q = vec.transform(queries)

    print(
        "MATRIX",
        analyzer,
        ngram,
        D.shape,
        "NNZ", D.nnz,
        flush=True
    )

    return Q.tocsr(), D.T.tocsr()



import gc

from sklearn.feature_extraction.text import TfidfVectorizer

assert len(ix) == 1000
assert len(pids) == 50000

vi_reference = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

assert np.array_equal(
    ix, vi_reference[hold]
)

assert not np.intersect1d(
    tune, hold
).size

N = len(ix)
P = len(pids)
K = 300
R = 5

print("\n===== FIXED SPARSE HOLDOUT =====")
print("ALIGNMENT PASSED")
print("CPU ONLY")
print("NO PARAMETER SEARCH")

def save_result(name, pred, scores, cfg):

    pred = np.asarray(
        pred,dtype=np.int32
    )

    assert pred.shape == (N,K)
    assert scores.shape == pred.shape
    assert np.isfinite(scores).all()
    assert ((pred>=0)&(pred<P)).all()

    assert all(
        len(np.unique(row)) == K
        for row in pred
    )

    h10 = (
        pred[:,:10] == gold[:,None]
    ).any(1)

    h300 = (
        pred == gold[:,None]
    ).any(1)

    result = {
        "config":cfg,
        "metrics":metrics(pred),
        "recover_v98":int(
            (h10&~base_hit).sum()
        ),
        "new_outside_v98_pool":int(
            (h300&~base_pool_hit).sum()
        )
    }

    np.savez_compressed(
        S/f"{name}_holdout.npz",
        indices=hold,
        global_indices=ix,
        gold=gold,
        predictions=pred,
        scores=scores
    )

    (S/f"{name}_summary.json").write_text(
        json.dumps(result,indent=2),
        encoding="utf-8"
    )

    print("\n",name,"FIXED HOLDOUT")
    print(json.dumps(result,indent=2),flush=True)

bm_jobs = [
    (
        "V111_0",
        "bm25f_v111/best_coverage.json"
    ),
    (
        "V111_1",
        "bm25f_v111/best.json"
    ),
    (
        "V112_0",
        "review_bm25_v112/best_coverage_tune.json"
    ),
    (
        "V112_1",
        "review_bm25_v112/best_recovery_tune.json"
    )
]

review_texts = []

for i in ix:

    rr = [
        textify(r.get("text",""))
        for r in rows[int(i)]["reviews"]
    ]

    assert len(rr)==R

    review_texts.extend(rr)

QR = vec.transform(
    review_texts
).tocsr()

def top2_review_search(index,qm):

    q = QR.copy()

    if qm=="binary":
        q.data[:]=1.

    elif qm=="log":
        q.data=np.log1p(q.data)

    else:
        raise ValueError(qm)

    T=index.T.tocsr()

    pred=np.empty(
        (N,K),np.int32
    )

    scores=np.empty(
        (N,K),np.float32
    )

    for start in tqdm(
        range(0,N,16),
        desc="V112 Top2"
    ):

        end=min(start+16,N)

        raw=(
            q[start*R:end*R]@T
        ).toarray().reshape(
            end-start,R,P
        )

        for j,s in enumerate(raw):

            signal=np.partition(
                s,-2,axis=0
            )[-2:].mean(axis=0)

            pp,vv=topk(signal)

            pred[start+j]=pp
            scores[start+j]=vv

    return pred,scores

last_key=None
index=None

for name,path in bm_jobs:

    cfg=read(O/path)

    b=cfg["b"]
    k1=cfg["k1"]
    weights=cfg["weights"]
    qm=cfg["query_mode"]

    key=(b,k1,tuple(weights))

    if key!=last_key:

        index=None

        norm=normalize_fields(b)

        index=bm25f_index(
            norm,weights,k1
        )

        del norm

        last_key=key

    aggregation=cfg.get(
        "aggregation","merged_reviews"
    )

    print(
        "\nRUNNING",name,cfg,
        flush=True
    )

    if aggregation=="merged_reviews":

        pred,scores=search(index,qm)

    elif aggregation=="top2":

        pred,scores=top2_review_search(
            index,qm
        )

    else:
        raise ValueError(aggregation)

    save_result(name,pred,scores,cfg)

print("\n===== BM25 COMPLETE =====")

del index
del matrices,lengths,Q,QR,vec

gc.collect()

titles=[
    textify(cat[str(p)].get("title"))
    for p in pids
]

features=[
    textify(cat[str(p)].get("features"))
    for p in pids
]

tf_jobs=[
    (
        "V113_best_tune",
        "tfidf_advanced_v113/best_tune.json"
    ),
    (
        "V113_best_recovery_tune",
        "tfidf_advanced_v113/best_recovery_tune.json"
    )
]

tf_configs=[
    (name,read(O/path))
    for name,path in tf_jobs
]

cfg=tf_configs[0][1]

wa="word"
wn=tuple(cfg["word_ngram"])
wb=cfg["word_binary"]

ca=cfg["char_analyzer"]
cn=tuple(cfg["char_ngram"])
cb=cfg["char_binary"]

for name,c in tf_configs:

    assert c["method"]=="word_char_field_hybrid"
    assert tuple(c["word_ngram"])==wn
    assert c["word_binary"]==wb
    assert c["char_analyzer"]==ca
    assert tuple(c["char_ngram"])==cn
    assert c["char_binary"]==cb

print("\n===== V113 FIXED TFIDF =====")

Qw,Dw=build(titles,wa,wn,wb)
Qc,Dc=build(titles,ca,cn,cb)
Qf,Df=build(features,wa,wn,wb)

hybrid_pred={
    name:np.empty((N,K),np.int32)
    for name,c in tf_configs
}

hybrid_scores={
    name:np.empty((N,K),np.float32)
    for name,c in tf_configs
}

for start in tqdm(
    range(0,N,16),
    desc="V113 fixed hybrid"
):

    end=min(start+16,N)

    sw=(Qw[start:end]@Dw).toarray()
    sc=(Qc[start:end]@Dc).toarray()
    sf=(Qf[start:end]@Df).toarray()

    for name,c in tf_configs:

        wc=c["char_weight"]
        wf=c["feature_weight"]

        raw=(
            (1-wc)*sw
            +wc*sc
            +wf*sf
        )

        for j,s in enumerate(raw):

            pp,vv=topk(s)

            hybrid_pred[name][start+j]=pp
            hybrid_scores[name][start+j]=vv

for name,c in tf_configs:

    save_result(
        name,
        hybrid_pred[name],
        hybrid_scores[name],
        c
    )

del Qw,Dw,Qc,Dc,Qf,Df
gc.collect()

print("\n===== V114 FIXED SPARSE FUSION =====")

trials=read(
    O/"sparse_fusion_v114/sparse_trials.json"
)

fixed=max(
    trials,
    key=lambda x:(
        x["R10"],
        x["R100"],
        x["R300"]
    )
)

print("ORIGINAL TUNE CONFIG",fixed)

source_map={
    "V58":
        O/"tfidf_v58_holdout/fixed_holdout.npz",
    "V113_best_tune":
        S/"V113_best_tune_holdout.npz",
    "V113_best_recovery_tune":
        S/"V113_best_recovery_tune_holdout.npz",
    "V111_0":
        S/"V111_0_holdout.npz",
    "V111_1":
        S/"V111_1_holdout.npz",
    "V112_0":
        S/"V112_0_holdout.npz",
    "V112_1":
        S/"V112_1_holdout.npz"
}

original_sources=read(
    O/"sparse_fusion_v114/sources.json"
)

assert set(source_map)==set(original_sources)

def aligned(path):

    with np.load(path) as z:

        source=(
            z["global_indices"]
            if "global_indices" in z
            else z["indices"]
        )

        assert len(source)==len(
            np.unique(source)
        )

        lookup={
            int(v):j
            for j,v in enumerate(source)
        }

        order=np.array([
            lookup[int(v)]
            for v in ix
        ])

        assert np.array_equal(
            z["gold"][order],gold
        )

        return z["predictions"][order].copy()

models={
    name:aligned(source_map[name])
    for name in original_sources
}

names=list(models)

ids=old_ids.copy()
mask=old_mask.copy()

def build_union():

    result=[]

    for i in range(N):

        row=[]
        seen=set()

        for source in (
            [ids[i,mask[i]]]
            +[models[n][i] for n in names]
        ):

            for x in source:

                x=int(x)

                if x>=0 and x not in seen:

                    seen.add(x)
                    row.append(x)

        result.append(row)

    width=max(map(len,result))

    u=np.full(
        (N,width),-1,np.int32
    )

    for i,row in enumerate(result):
        u[i,:len(row)]=row

    return u

union=build_union()
umask=union>=0

def ranks(rows,candidates,valid):

    out=np.full(
        candidates.shape,np.inf,np.float32
    )

    for i in range(N):

        lookup={}

        for rank,p in enumerate(rows[i],1):

            if p>=0:
                lookup.setdefault(int(p),rank)

        for j in np.flatnonzero(valid[i]):

            out[i,j]=lookup.get(
                int(candidates[i,j]),np.inf
            )

    return out

uranks={
    n:ranks(models[n],union,umask)
    for n in names
}

k=fixed["k"]

signals={
    n:1/(k+uranks[n])
    for n in names
}

families={}

for n in names:

    family=n.split("_")[0]

    families.setdefault(
        family,[]
    ).append(n)

group={
    f:np.mean(
        [signals[n] for n in ns],
        axis=0
    )
    for f,ns in families.items()
}

method=fixed["method"]

if method=="single":

    score=signals[fixed["model"]]

elif method=="family_equal":

    score=np.mean(
        list(group.values()),axis=0
    )

elif method=="family_weighted":

    score=(
        sum(group.values())
        +fixed["weight"]*group[fixed["family"]]
    )

else:

    raise ValueError(method)

order=np.argsort(
    -np.where(umask,score,-np.inf),
    axis=1,
    kind="stable"
)[:,:300]

pred=np.take_along_axis(
    union,order,axis=1
)

values=np.take_along_axis(
    score,order,axis=1
)

assert pred.shape==(N,300)

assert all(
    len(np.unique(row[row>=0]))==
    int((row>=0).sum())
    for row in pred
)

np.savez_compressed(
    S/"V114_holdout.npz",
    indices=hold,
    global_indices=ix,
    gold=gold,
    predictions=pred,
    scores=values
)

print("V114 HOLDOUT",metrics(pred))

print("\n===== ALL SPARSE RESULTS =====")

for name,path in source_map.items():

    p=models[name]

    print(
        name,
        {
            f"R{k}":float(
                (p[:,:k]==gold[:,None]).any(1).mean()
            )
            for k in (10,50,100,300)
            if k<=p.shape[1]
        }
    )

print("V114",metrics(pred))

print("\nELAPSED",round(time.time()-started,2))
print("OUTPUT",S)
print("V118D-2D FINISHED")
print("NO HOLDOUT PARAMETER SEARCH")
