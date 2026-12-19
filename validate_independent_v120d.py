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
from scipy.stats import rankdata

started=time.time()

O=Path("outputs")
S=O/"independent_ranker_v120d"
S.mkdir(exist_ok=True)

cfg=json.loads(
    (O/"independent_ranker_v120c/best.json")
    .read_text(encoding="utf-8-sig")
)

assert cfg["budget"]==30
assert cfg["method"]=="boundary_rrf"
assert cfg["protect"]==3
assert cfg["weight"]==2.0

with np.load(
    O/"independent_hybrid_v119/holdout_top300.npz"
) as z:

    ids=z["ids"].copy()
    mask=z["mask"].astype(bool)
    gold=z["gold"].copy()
    ix=z["indices"].copy()
    gix=z["global_indices"].copy()
    retrieval=z["scores"].copy()

with np.load(
    O/"hybrid_retrieval_v15/pool_top300.npz"
) as z:

    assert np.array_equal(ix,z["holdout_indices"])
    assert np.array_equal(gold,z["gold"][ix])
    assert not np.intersect1d(ix,z["tune_indices"]).size

with np.load(
    O/"expanded_ce_holdout_v118e2/results_1000.npz"
) as z:

    old=z["ids"].copy()
    oldmask=z["mask"].astype(bool)
    old_scores=z["scores"].copy()

    assert np.array_equal(ix,z["indices"])
    assert np.array_equal(gold,z["gold"])

assert ids.shape==(1000,300)

ce=np.full(
    ids.shape,np.nan,np.float32
)

for i in range(len(ids)):

    valid=oldmask[i]&np.isfinite(old_scores[i])

    lookup={
        int(p):float(s)
        for p,s in zip(
            old[i,valid],
            old_scores[i,valid]
        )
    }

    for j in np.flatnonzero(mask[i]):

        p=int(ids[i,j])

        if p in lookup:
            ce[i,j]=lookup[p]

print("===== HOLDOUT CACHE =====")

for k in (10,20,30,50,100,200,300):

    cached=int(
        np.isfinite(ce[:,:k]).sum()
    )

    total=int(mask[:,:k].sum())

    print(
        "TOP",k,
        "CACHED",cached,
        "PENDING",total-cached,
        "REUSE",round(cached/total,6)
    )

np.savez_compressed(
    S/"holdout_top300_ce_ready.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=ids,
    mask=mask,
    retrieval_scores=retrieval,
    ce_scores=ce,
    cached=mask&np.isfinite(ce),
    pending=mask&~np.isfinite(ce)
)

K=cfg["budget"]
protect=cfg["protect"]
weight=cfg["weight"]

if not np.isfinite(ce[:,:K]).all():

    print("TOP30 CACHE INCOMPLETE")
    print(
        "MISSING",
        int((~np.isfinite(ce[:,:K])).sum())
    )

    raise SystemExit(0)

cand=ids[:,:K]
c=ce[:,:K]

cr=np.asarray([
    rankdata(-r,method="average")
    for r in c
],np.float32)

pos=np.broadcast_to(
    np.arange(1,K+1),
    cand.shape
).astype(np.float32)

score=(
    1/(20+pos)
    +weight/(20+cr)
)

order=np.argsort(
    -score,axis=1,kind="stable"
)

pred=np.take_along_axis(
    cand,order,axis=1
)

for i in range(len(pred)):

    front=cand[i,:protect]
    keep=set(front)

    rest=[
        p for p in pred[i]
        if p not in keep
    ]

    pred[i]=np.r_[front,rest]

assert np.array_equal(
    pred[:,:protect],
    cand[:,:protect]
)

assert np.array_equal(
    np.sort(pred,axis=1),
    np.sort(cand,axis=1)
)

def hits(p,k=10):

    return (
        p[:,:k]==gold[:,None]
    ).any(1)

def metrics(p):

    return {
        f"R{k}":float(hits(p,k).mean())
        for k in (1,5,10,20,30,50,100,200,300)
        if k<=p.shape[1]
    }

base_hit=hits(cand)
new_hit=hits(pred)

gain=new_hit&~base_hit
loss=~new_hit&base_hit

full_pred=np.concatenate([
    pred,
    ids[:,K:]
],axis=1)

print("\n===== FIXED HOLDOUT RESULTS =====")
print("CONFIG",cfg)
print("HYBRID",metrics(ids))
print("V120D",metrics(full_pred))
print("GAIN",int(gain.sum()))
print("LOSS",int(loss.sum()))

print("\n===== ERROR ANALYSIS =====")

wrong=~new_hit

gold_in30=hits(ids,30)
gold_in50=hits(ids,50)
gold_in100=hits(ids,100)
gold_in300=hits(ids,300)

print("TOTAL FAILURES",int(wrong.sum()))

print(
    "GOLD IN TOP30",
    int((wrong&gold_in30).sum())
)

print(
    "GOLD IN TOP31-50",
    int((wrong&~gold_in30&gold_in50).sum())
)

print(
    "GOLD IN TOP51-100",
    int((wrong&~gold_in50&gold_in100).sum())
)

print(
    "GOLD IN TOP101-300",
    int((wrong&~gold_in100&gold_in300).sum())
)

print(
    "RETRIEVAL MISS",
    int((wrong&~gold_in300).sum())
)

ce_wrong=0
retrieval_wrong=0
both_wrong=0
ce_top10=0

margins=[]

for i in np.flatnonzero(wrong&gold_in30):

    j=int(
        np.flatnonzero(
            cand[i]==gold[i]
        )[0]
    )

    a=pos[i,j]>10
    b=cr[i,j]>10

    if a and b:
        both_wrong+=1

    elif a:
        retrieval_wrong+=1

    elif b:
        ce_wrong+=1

    if cr[i,j]<=10:
        ce_top10+=1

    margins.append(
        float(
            np.sort(c[i])[-10]-c[i,j]
        )
    )

print("CE WRONG ONLY",ce_wrong)
print("RETRIEVAL WRONG ONLY",retrieval_wrong)
print("BOTH SIGNALS WRONG",both_wrong)
print("CE TOP10 BUT FINAL WRONG",ce_top10)

if margins:

    print(
        "MEAN CE BOUNDARY MARGIN",
        float(np.mean(margins))
    )

    print(
        "MEDIAN CE BOUNDARY MARGIN",
        float(np.median(margins))
    )

np.savez_compressed(
    S/"fixed_holdout.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    ids=ids,
    mask=mask,
    predictions=full_pred
)

report={
    "config":cfg,
    "baseline":metrics(ids),
    "final":metrics(full_pred),
    "gain":int(gain.sum()),
    "loss":int(loss.sum()),
    "failures":int(wrong.sum())
}

(S/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("\n===== V120D FINAL =====")
print(json.dumps(report,indent=2))
print("ELAPSED",round(time.time()-started,2))
print("CPU ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")
print("V120D FINISHED")
