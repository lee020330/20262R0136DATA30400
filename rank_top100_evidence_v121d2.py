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
import re
import html
import time
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm

started=time.time()

O=Path("outputs")
D=O/"independent_features_v121d1"
S=O/"independent_evidence_v121d2"
S.mkdir(exist_ok=True)

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

with np.load(D/"tune_features.npz") as z:
    ids=z["ids"].copy()
    gold=z["gold"].copy()
    ix=z["indices"].copy()
    gix=z["global_indices"].copy()
    mask=z["mask"].astype(bool)
    legacy=z["features"].copy()
    names=z["feature_names"].tolist()
    ce=z["ce"].copy()
    retrieval=z["retrieval"].copy()

N,K=ids.shape

assert (N,K)==(1000,100)
assert mask.all()
assert legacy.shape==(N,K,58)
assert np.isfinite(legacy).all()

with np.load(
    O/"hybrid_retrieval_v15/pool_top300.npz"
) as z:
    assert np.array_equal(ix,z["tune_indices"])
    assert np.array_equal(gold,z["gold"][ix])
    assert not np.intersect1d(
        ix,z["holdout_indices"]
    ).size

vi=np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

assert np.array_equal(gix,vi[ix])

rows=read("data/train_gold.json")
pids=list(map(str,read(O/"product_ids.json")))

cat={
    str(x["item_id"]):x
    for x in read("data/catalog.json")
}

assert len(pids)==len(cat)==50000
assert set(pids)==set(cat)

mp={p:i for i,p in enumerate(pids)}

assert np.array_equal(
    gold,
    [
        mp[str(rows[int(i)]["item_id"])]
        for i in gix
    ]
)

def clean(x):

    if isinstance(x,list):
        return " ".join(map(clean,x))

    if isinstance(x,dict):
        return " ".join(map(clean,x.values()))

    return re.sub(
        r"\s+"," ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip().lower()

STOP=set(ENGLISH_STOP_WORDS)|set("""
product item great good nice amazing love
perfect excellent bought purchase purchased
recommend amazon shipping delivery review
reviews stars quality works working use using
""".split())

WORD=re.compile(r"[a-z0-9]+")
NUM=re.compile(r"\b\d+(?:\.\d+)?\b")

MODEL=re.compile(
    r"\b(?=[a-z0-9-]{3,}\b)"
    r"(?=[a-z0-9-]*[a-z])"
    r"(?=[a-z0-9-]*\d)"
    r"[a-z0-9]+(?:-[a-z0-9]+)*\b"
)

def words(t):
    return [
        w for w in WORD.findall(t)
        if len(w)>=2 and w not in STOP
    ]

def bigrams(t):
    w=WORD.findall(t)
    return {
        (a,b)
        for a,b in zip(w[:-1],w[1:])
        if a not in STOP or b not in STOP
    }

print("BUILD PRODUCT EVIDENCE",flush=True)

titles=[]
full=[]
df=Counter()

for p in tqdm(pids,desc="Catalog"):

    x=cat[p]

    title=clean(x.get("title"))

    doc=" ".join(
        clean(x.get(k))
        for k in (
            "title","store",
            "features","description"
        )
    )

    titles.append(title)
    full.append(doc)

    df.update(set(words(doc)))

idf={
    w:min(
        8.,
        float(np.log(
            (len(pids)+1)/(f+1)
        ))
    )
    for w,f in df.items()
}

def weight(ws):
    return sum(
        idf.get(w,8.)
        for w in ws
    )

@lru_cache(maxsize=50000)
def product(pid):

    x=cat[pids[pid]]

    t=titles[pid]
    d=full[pid]

    f=clean(x.get("features"))
    desc=clean(x.get("description"))
    store=clean(x.get("store"))

    return {
        "title":set(words(t)),
        "full":set(words(d)),
        "feature":set(words(f)),
        "description":set(words(desc)),
        "store":set(words(store)),
        "title_bigram":bigrams(t),
        "full_bigram":bigrams(d),
        "numbers":set(NUM.findall(d)),
        "models":set(MODEL.findall(t)),
        "rare":{
            w for w in words(d)
            if idf.get(w,0)>=5
        }
    }

def query(row):

    reviews=[
        clean(r.get("text",""))
        for r in row["reviews"]
        if isinstance(r,dict)
    ][:5]

    reviews=reviews or [""]

    sets=[
        set(words(r))
        for r in reviews
    ]

    joined=" ".join(reviews)
    union=set().union(*sets)

    counts=Counter()

    for s in sets:
        counts.update(s)

    return {
        "sets":sets,
        "words":union,
        "counts":counts,
        "bigram":set().union(
            *(bigrams(r) for r in reviews)
        ),
        "numbers":set(NUM.findall(joined)),
        "models":set(MODEL.findall(joined)),
        "rare":{
            w for w in union
            if idf.get(w,0)>=5
        }
    }

ev_names=[]

for field in (
    "title",
    "full",
    "feature",
    "description",
    "store"
):
    ev_names.extend([
        field+"_idf_match",
        field+"_query_coverage",
        field+"_product_coverage",
        field+"_jaccard",
        field+"_review_max",
        field+"_review_mean",
        field+"_review_agreement"
    ])

ev_names.extend([
    "title_bigram_count",
    "full_bigram_count",
    "rare_match_count",
    "rare_match_idf",
    "rare_query_coverage",
    "numeric_match_count",
    "numeric_query_coverage",
    "model_match_count",
    "model_query_coverage",
    "model_product_coverage",
    "model_no_overlap"
])

E=np.zeros(
    (N,K,len(ev_names)),
    np.float32
)

print("BUILD QUERY-PRODUCT FEATURES")

for i in tqdm(range(N),desc="Evidence"):

    q=query(rows[int(gix[i])])

    qw=q["words"]
    qweight=max(weight(qw),1e-6)

    review_weights=[
        max(weight(s),1e-6)
        for s in q["sets"]
    ]

    for j,pid in enumerate(ids[i]):

        p=product(int(pid))
        vals=[]

        for field in (
            "title",
            "full",
            "feature",
            "description",
            "store"
        ):

            pw=p[field]

            match=qw&pw

            mw=weight(match)
            pwgt=max(weight(pw),1e-6)

            rs=[
                weight(r&pw)/denom
                for r,denom in zip(
                    q["sets"],review_weights
                )
            ]

            agreement=sum(
                idf.get(w,8.)*
                max(q["counts"][w]-1,0)
                for w in match
            )

            vals.extend([
                mw,
                mw/qweight,
                mw/pwgt,
                mw/max(
                    qweight+pwgt-mw,1e-6
                ),
                max(rs),
                np.mean(rs),
                agreement
            ])

        rare=q["rare"]&p["rare"]
        nums=q["numbers"]&p["numbers"]
        models=q["models"]&p["models"]

        vals.extend([
            len(q["bigram"]&p["title_bigram"]),
            len(q["bigram"]&p["full_bigram"]),
            len(rare),
            weight(rare),
            len(rare)/max(len(q["rare"]),1),
            len(nums),
            len(nums)/max(len(q["numbers"]),1),
            len(models),
            len(models)/max(len(q["models"]),1),
            len(models)/max(len(p["models"]),1),
            float(
                bool(q["models"])
                and bool(p["models"])
                and not bool(models)
            )
        ])

        E[i,j]=vals

assert np.isfinite(E).all()

def norm(x):
    return (
        x-x.mean(1,keepdims=True)
    )/np.maximum(
        x.std(1,keepdims=True),1e-6
    )

EZ=norm(E)

F=np.concatenate(
    [legacy,E,EZ],
    axis=-1
).astype(np.float32)

feature_names=(
    names+ev_names+
    [n+"_z" for n in ev_names]
)

Y=(ids==gold[:,None]).astype(int)

assert F.shape[-1]==len(feature_names)
assert np.isfinite(F).all()

print("LEGACY FEATURES",legacy.shape[-1])
print("EVIDENCE FEATURES",E.shape[-1])
print("TOTAL FEATURES",F.shape[-1])

def fresh():

    return lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=12,
        n_estimators=150,
        learning_rate=.035,
        num_leaves=15,
        min_child_samples=100,
        reg_lambda=5,
        n_jobs=6,
        random_state=42,
        verbosity=-1
    )

def ranking(s):

    return np.take_along_axis(
        ids,
        np.argsort(
            -s,axis=1,kind="stable"
        ),
        axis=1
    )

base_hit=(
    ids[:,:10]==gold[:,None]
).any(1)

def metrics(p):

    h=(
        p[:,:10]==gold[:,None]
    ).any(1)

    return {
        "R1":float((p[:,0]==gold).mean()),
        "R5":float(
            (p[:,:5]==gold[:,None]).any(1).mean()
        ),
        "R10":float(h.mean()),
        "gain":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum())
    }

def ranks(x):

    return np.asarray([
        rankdata(-r,method="average")
        for r in x
    ],np.float32)

cv=KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results={}
saved={}

with np.load(D/"tune_features.npz") as z:

    previous=z["expanded_oof"].copy()

    previous_pred=(
        z["expanded_fusion_predictions"].copy()
    )

results["V121D-1_ranker"]=metrics(
    ranking(previous)
)

results["V121D-1_fusion"]=metrics(
    previous_pred
)

for name,X in (
    ("evidence_only",np.concatenate([E,EZ],axis=-1)),
    ("combined",F)
):

    print("\n===== TRAIN",name,"=====")

    oof=np.zeros(ids.shape,np.float32)
    seen=np.zeros(N,bool)

    for fold,(tr,va) in enumerate(
        cv.split(ids),1
    ):

        model=fresh()

        model.fit(
            X[tr].reshape(-1,X.shape[-1]),
            Y[tr].ravel(),
            group=[K]*len(tr)
        )

        oof[va]=model.predict(
            X[va].reshape(-1,X.shape[-1])
        ).reshape(len(va),K)

        seen[va]=True

        p=np.take_along_axis(
            ids[va],
            np.argsort(
                -oof[va],
                axis=1,
                kind="stable"
            )[:,:10],
            axis=1
        )

        print(
            "FOLD",fold,
            "R10",
            float(
                (p==gold[va,None]).any(1).mean()
            )
        )

    assert seen.all()

    results[name]=metrics(ranking(oof))

    saved[name+"_oof"]=oof

    pos=np.broadcast_to(
        np.arange(1,K+1),
        ids.shape
    ).astype(np.float32)

    fusion=(
        1/(20+pos)
        +.5/(20+ranks(ce))
        +1/(20+ranks(oof))
    )

    pred=ranking(fusion)

    results[name+"_fusion"]=metrics(pred)

    saved[name+"_predictions"]=pred

    model=fresh()

    model.fit(
        X.reshape(-1,X.shape[-1]),
        Y.ravel(),
        group=[K]*N
    )

    model.booster_.save_model(
        str(S/f"{name}_ranker.txt")
    )

    if name=="combined":

        imp=model.booster_.feature_importance(
            importance_type="gain"
        )

        order=np.argsort(-imp)

        print("\n===== FEATURE IMPORTANCE =====")

        for j in order[:25]:

            print(
                feature_names[j],
                round(float(imp[j]),4)
            )

        print("\n===== NEW EVIDENCE IMPORTANCE =====")

        added=[
            j for j in order
            if j>=legacy.shape[-1]
        ]

        for j in added[:15]:

            print(
                feature_names[j],
                round(float(imp[j]),4)
            )

print("\n===== V121D-2 FINAL =====")

print(json.dumps(results,indent=2))

np.savez_compressed(
    S/"tune_features.npz",
    indices=ix,
    global_indices=gix,
    ids=ids,
    gold=gold,
    mask=mask,
    ce=ce,
    retrieval=retrieval,
    features=F,
    evidence=E,
    feature_names=np.asarray(feature_names),
    labels=Y,
    **saved
)

(S/"summary.json").write_text(
    json.dumps(results,indent=2),
    encoding="utf-8"
)

print("TOTAL FEATURES",F.shape[-1])
print("ELAPSED",round(time.time()-started,2))
print("CPU ONLY")
print("NO GPU INFERENCE")
print("NO FUSION WEIGHT SEARCH")
print("TUNE ONLY")
print("OUTPUT",S)
print("V121D-2 FINISHED")
