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
from tqdm import tqdm

started=time.time()

O=Path("outputs")
D=O/"test_retrieval_v119"
S=O/"independent_hybrid_v119"
S.mkdir(exist_ok=True)

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

rows=read("data/test_queries.json")
qids=np.asarray([
    str(r["query_id"]) for r in rows
])

vi=np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O/"hybrid_retrieval_v15/pool_top300.npz"
) as z:
    gold=z["gold"].copy()
    tune=z["tune_indices"].copy()
    hold=z["holdout_indices"].copy()

assert len(qids)==19858
assert len(np.unique(qids))==19858
assert len(vi)==2000
assert not np.intersect1d(tune,hold).size

def aligned(path,key,ix):

    with np.load(O/path) as z:

        lookup={
            int(v):j
            for j,v in enumerate(z["indices"])
        }

        order=[
            lookup[int(v)]
            for v in vi[ix]
        ]

        assert np.array_equal(
            z["gold"][order],
            gold[ix]
        )

        return z[key][order].copy()

def test_load(name,k):

    with np.load(D/f"{name}_test.npz") as z:

        assert np.array_equal(
            z["query_ids"],qids
        )

        p=z["predictions"].copy()

    assert p.shape==(19858,k)
    assert ((p>=0)&(p<50000)).all()

    return p

v14val=np.load(
    O/"supervised_retriever_rebuilt/val_top100.npy"
)

assert v14val.shape==(2000,100)

v14split=np.asarray(
    read(O/"data_split.json")["val_indices"]
)

assert np.array_equal(v14split,vi)

tune_sources=[
    aligned(
        "retriever_dual_v71/20261127231946216912/tune_predictions.npz",
        "after",tune
    ),
    aligned(
        "tfidf_wordchar_v58/best_tune.npz",
        "predictions",tune
    ),
    v14val[tune]
]

hold_sources=[
    aligned(
        "dual_holdout_v71/20261127231946216912/predictions.npz",
        "V71",hold
    ),
    aligned(
        "tfidf_v58_holdout/fixed_holdout.npz",
        "predictions",hold
    ),
    v14val[hold]
]

test_sources=[
    test_load("V71",300),
    test_load("V58",100),
    test_load("V14",100)
]

names=["V71","V58","V14"]
weights=(1.,.25,.25)
k=20

def fuse(sources,label):

    N=len(sources[0])

    out=np.full(
        (N,300),-1,np.int32
    )

    values=np.zeros(
        (N,300),np.float32
    )

    for i in tqdm(range(N),desc=label):

        score={}

        for arr,w in zip(sources,weights):

            seen=set()

            for r,p in enumerate(arr[i],1):

                p=int(p)

                if p<0 or p in seen:
                    continue

                seen.add(p)

                score[p]=score.get(
                    p,0.
                )+w/(k+r)

        order=sorted(
            score,
            key=lambda p:(-score[p],p)
        )[:300]

        out[i,:len(order)]=order

        values[i,:len(order)]=[
            score[p] for p in order
        ]

    return out,values

def metrics(p,g):

    return {
        f"R{x}":round(
            float(
                (p[:,:x]==g[:,None]).any(1).mean()
            ),6
        )
        for x in (1,5,10,20,50,100,200,300)
        if x<=p.shape[1]
    }

report={}

for label,ix,sources in (
    ("tune",tune,tune_sources),
    ("holdout",hold,hold_sources)
):

    print("\n=====",label.upper(),"=====")

    report[label]={}

    for name,p in zip(names,sources):

        m=metrics(p,gold[ix])

        report[label][name]=m

        print(name,m)

    pred,score=fuse(sources,label)

    m=metrics(pred,gold[ix])

    report[label]["hybrid"]=m

    print("HYBRID",m)

    np.savez_compressed(
        S/f"{label}_top300.npz",
        indices=ix,
        global_indices=vi[ix],
        gold=gold[ix],
        ids=pred,
        mask=pred>=0,
        scores=score,
        predictions=pred
    )

print("\n===== TEST FUSION =====")

pred,score=fuse(
    test_sources,"Test RRF"
)

assert pred.shape==(19858,300)
assert (pred>=0).all()

assert np.all(
    np.diff(np.sort(pred,axis=1),axis=1)>0
)

np.savez_compressed(
    S/"test_top300.npz",
    query_ids=qids,
    indices=np.arange(len(qids)),
    ids=pred,
    mask=pred>=0,
    scores=score,
    predictions=pred
)

with np.load(D.parent/"deploy_v27/test_pool.npz") as z:

    old_ids=z["ids"].copy()

    old_qids=z["query_ids"].astype(str)

lookup={
    q:j for j,q in enumerate(old_qids)
}

assert len(lookup)==len(qids)

order=[lookup[q] for q in qids]

old_ids=old_ids[order]

old_ce=np.load(
    O/"deploy_v27/test_ce.npy"
)[order]

reuse={}

for budget in (30,50,100,200,300):

    count=0

    for i in range(len(qids)):

        cached=set(
            old_ids[i,np.isfinite(old_ce[i])]
        )

        count+=sum(
            int(p) in cached
            for p in pred[i,:budget]
        )

    total=len(qids)*budget

    reuse[str(budget)]={
        "total":total,
        "reusable":int(count),
        "pending":int(total-count)
    }

    print(
        "TOP",budget,
        "TOTAL",total,
        "REUSABLE",count,
        "PENDING",total-count
    )

report["config"]={
    "k":k,
    "weights":dict(zip(names,weights))
}

report["test_cache_reuse"]=reuse

(S/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("\n===== V119E-4 FINAL =====")
print(json.dumps(report,indent=2))
print("ELAPSED",round(time.time()-started,2))
print("OUTPUT",S)
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")
print("V119E-4 FINISHED")
