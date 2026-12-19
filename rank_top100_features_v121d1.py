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
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import KFold

started=time.time()

O=Path("outputs")
S=O/"independent_features_v121d1"
S.mkdir(exist_ok=True)

K=100

with np.load(
    O/"independent_ce_v121c/tune_top100.npz"
) as z:

    ids=z["ids"].copy()
    gold=z["gold"].copy()
    ix=z["indices"].copy()
    gix=z["global_indices"].copy()
    ce=z["ce_scores"].copy()
    retrieval=z["retrieval_scores"].copy()
    mask=z["mask"].astype(bool)

assert ids.shape==(1000,K)
assert mask.all()
assert np.isfinite(ce).all()
assert np.isfinite(retrieval).all()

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

def aligned(path,key):

    with np.load(O/path) as z:

        lookup={
            int(v):j
            for j,v in enumerate(z["indices"])
        }

        order=[
            lookup[int(i)]
            for i in gix
        ]

        assert np.array_equal(
            z["gold"][order],gold
        )

        return z[key][order].copy()

bert=aligned(
    "retriever_dual_v71/20261127231946216912/tune_predictions.npz",
    "after"
)

sparse=aligned(
    "tfidf_wordchar_v58/best_tune.npz",
    "predictions"
)

v14=np.load(
    O/"supervised_retriever_rebuilt/val_top100.npy"
)[ix]

split=json.loads(
    (O/"data_split.json")
    .read_text(encoding="utf-8-sig")
)

assert np.array_equal(
    np.asarray(split["val_indices"]),vi
)

sources={
    "V71":bert,
    "V58":sparse,
    "V14":v14
}

N=len(ids)

def ranks(x):

    return np.asarray([
        rankdata(-r,method="average")
        for r in x
    ],np.float32)

def norm(x):

    return (
        x-x.mean(1,keepdims=True)
    )/np.maximum(
        x.std(1,keepdims=True),1e-6
    )

def source_ranks(rows):

    result=np.full(
        ids.shape,301,np.float32
    )

    for i in range(N):

        lookup={
            int(p):j+1
            for j,p in enumerate(rows[i])
            if p>=0
        }

        result[i]=[
            lookup.get(int(p),301)
            for p in ids[i]
        ]

    return result

pos=np.broadcast_to(
    np.arange(1,K+1),
    ids.shape
).astype(np.float32)

cr=ranks(ce)

features=[]
names=[]

def add(name,x):

    x=np.broadcast_to(
        x,ids.shape
    ).astype(np.float32)

    assert np.isfinite(x).all()

    features.append(x)
    names.append(name)

add("ce_raw",ce)
add("ce_z",norm(ce))
add("ce_margin_best",ce-ce.max(1,keepdims=True))
add("ce_rank",cr/K)
add("ce_rr",1/(1+cr))
add("retrieval_raw",retrieval)
add("retrieval_z",norm(retrieval))
add("retrieval_rank",pos/K)
add("retrieval_rr",1/(1+pos))
add("ce_rr20",1/(20+cr))
add("retrieval_rr20",1/(20+pos))
add("ce_retrieval_gap",cr-pos)
add("ce_retrieval_abs_gap",np.abs(cr-pos))
add("ce_std",ce.std(1,keepdims=True))
add("retrieval_std",retrieval.std(1,keepdims=True))

legacy=np.stack(features,axis=-1)

sr=[]

for name,rows in sources.items():

    r=source_ranks(rows)

    sr.append(r)

    add(name+"_rank",r/301)

    add(
        name+"_rr",
        np.where(
            r<=300,
            1/(20+r),
            0
        )
    )

    add(name+"_present",r<=300)

    for k in (5,10,20,30,50,100):

        add(
            name+f"_top{k}",
            r<=k
        )

R=np.stack(sr,axis=-1)

for k in (5,10,20,30,50,100):

    add(
        f"agreement_top{k}",
        (R<=k).sum(-1)
    )

add("source_best_rank",R.min(-1)/301)
add("source_worst_rank",R.max(-1)/301)
add("source_mean_rank",R.mean(-1)/301)
add("source_rank_std",R.std(-1)/301)

add(
    "source_rr_sum",
    np.where(
        R<=300,
        1/(20+R),
        0
    ).sum(-1)
)

add(
    "source_ce_rank_gap",
    R.min(-1)-cr
)

boundary_ce=np.sort(
    ce,axis=1
)[:,-10,None]

add(
    "ce_boundary_margin",
    ce-boundary_ce
)

add(
    "retrieval_boundary_margin",
    retrieval-retrieval[:,9,None]
)

add(
    "ce_boundary_rank_gap",
    cr-10
)

add(
    "retrieval_boundary_rank_gap",
    pos-10
)

F=np.stack(
    features,axis=-1
).astype(np.float32)

Y=(ids==gold[:,None]).astype(int)

print("FEATURE COUNT",F.shape[-1])
print("LEGACY FEATURES",legacy.shape[-1])
print("NEW FEATURES",F.shape[-1]-legacy.shape[-1])
print("POSITIVE GROUPS",int(Y.any(1).sum()))

base_hit=(
    ids[:,:10]==gold[:,None]
).any(1)

def ranking(s):

    return np.take_along_axis(
        ids,
        np.argsort(
            -s,axis=1,kind="stable"
        ),
        axis=1
    )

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

cv=KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results={}
predictions={}
all_scores={}

results["hybrid"]=metrics(ids)

for name,X in (
    ("legacy",legacy),
    ("expanded",F)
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

        p=ids[va][
            np.arange(len(va))[:,None],
            np.argsort(
                -oof[va],
                axis=1,
                kind="stable"
            )[:,:10]
        ]

        print(
            "FOLD",fold,
            "R10",
            float(
                (p==gold[va,None]).any(1).mean()
            )
        )

    assert seen.all()

    p=ranking(oof)

    results[name]=metrics(p)
    predictions[name]=p
    all_scores[name]=oof

    print(name,results[name])

    model=fresh()

    model.fit(
        X.reshape(-1,X.shape[-1]),
        Y.ravel(),
        group=[K]*N
    )

    model.booster_.save_model(
        str(S/f"{name}_ranker.txt")
    )

    if name=="expanded":

        imp=model.booster_.feature_importance(
            importance_type="gain"
        )

        print("\n===== FEATURE IMPORTANCE =====")

        order=np.argsort(-imp)

        for j in order[:20]:

            print(
                names[j],
                round(float(imp[j]),4)
            )

        (S/"feature_importance.json").write_text(
            json.dumps({
                names[j]:float(imp[j])
                for j in order
            },indent=2),
            encoding="utf-8"
        )

er=ranks(all_scores["expanded"])

fusion=(
    1/(20+pos)
    +.5/(20+cr)
    +1/(20+er)
)

predictions["expanded_fusion"]=ranking(fusion)

results["expanded_fusion"]=metrics(
    predictions["expanded_fusion"]
)

np.savez_compressed(
    S/"tune_features.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=ids,
    mask=mask,
    features=F,
    feature_names=np.asarray(names),
    labels=Y,
    ce=ce,
    retrieval=retrieval,
    legacy_oof=all_scores["legacy"],
    expanded_oof=all_scores["expanded"],
    **{
        name+"_predictions":p
        for name,p in predictions.items()
    }
)

(S/"summary.json").write_text(
    json.dumps(results,indent=2),
    encoding="utf-8"
)

print("\n===== V121D-1 FINAL =====")
print(json.dumps(results,indent=2))
print("FEATURE COUNT",F.shape[-1])
print("ELAPSED",round(time.time()-started,2))
print("CPU ONLY")
print("NO GPU INFERENCE")
print("NO FUSION WEIGHT SEARCH")
print("TUNE ONLY")
print("OUTPUT",S)
print("V121D-1 FINISHED")
