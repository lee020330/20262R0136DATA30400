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

started=time.time()

O=Path("outputs")
S=O/"independent_ranking_v120"
S.mkdir(exist_ok=True)

with np.load(
    O/"independent_hybrid_v119/tune_top300.npz"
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

    assert np.array_equal(
        ix,z["tune_indices"]
    )

    assert np.array_equal(
        gold,z["gold"][ix]
    )

    assert not np.intersect1d(
        ix,z["holdout_indices"]
    ).size

assert ids.shape==(1000,300)
assert np.array_equal(mask,ids>=0)

ce=np.full(
    ids.shape,np.nan,np.float32
)

sources=[
    "expanded_ce_v116/results_1000.npz",
    "expanded_ce_v97/results_1000.npz",
    "hybrid_ce_v74/results_1000.npz"
]

for path in sources:

    p=O/path

    if not p.exists():
        print("OPTIONAL CACHE MISSING",p)
        continue

    with np.load(p) as z:

        old=z["ids"].copy()
        oldmask=z["mask"].astype(bool)
        scores=z["scores"].copy()

        source_ix=z["indices"].copy()
        source_gold=z["gold"].copy()

    assert len(np.unique(source_ix))==len(source_ix)

    lookup={
        int(v):j
        for j,v in enumerate(source_ix)
    }

    assert all(int(v) in lookup for v in ix)

    order=[lookup[int(v)] for v in ix]

    assert np.array_equal(
        source_gold[order],gold
    )

    old=old[order]
    oldmask=oldmask[order]
    scores=scores[order]

    added=0
    common=0
    errors=[]

    for i in range(len(ids)):

        valid=oldmask[i]&np.isfinite(scores[i])

        cache={
            int(p):float(s)
            for p,s in zip(
                old[i,valid],
                scores[i,valid]
            )
        }

        for j in np.flatnonzero(mask[i]):

            p=int(ids[i,j])

            if p not in cache:
                continue

            value=cache[p]

            if np.isfinite(ce[i,j]):

                common+=1

                errors.append(
                    abs(float(ce[i,j])-value)
                )

            else:

                ce[i,j]=value
                added+=1

    max_error=max(errors,default=0.)

    print(
        "SOURCE",path,
        "ADDED",added,
        "COMMON",common,
        "MAX ERROR",max_error
    )

    assert max_error<=1e-4

cached=mask&np.isfinite(ce)
pending=mask&~cached

print("\n===== V120A CACHE ANALYSIS =====")

report={}

for k in (10,20,30,50,100,200,300):

    m=mask[:,:k]
    c=cached[:,:k]
    h=(ids[:,:k]==gold[:,None])&m

    entry={
        "coverage":float(h.any(1).mean()),
        "total_pairs":int(m.sum()),
        "cached_pairs":int(c.sum()),
        "pending_pairs":int(
            pending[:,:k].sum()
        ),
        "reuse_ratio":float(
            c.sum()/max(1,m.sum())
        ),
        "complete_queries":int(
            ((~m)|c).all(1).sum()
        ),
        "gold_cached":int(
            (h&c).any(1).sum()
        )
    }

    report[str(k)]=entry

    print(
        "TOP",k,
        json.dumps(entry)
    )

print("\n===== RETRIEVAL ERROR ANALYSIS =====")

h=ids==gold[:,None]

ranks=np.where(
    h.any(1),
    h.argmax(1)+1,
    9999
)

for lo,hi in (
    (1,5),
    (6,10),
    (11,15),
    (16,20),
    (21,30),
    (31,50),
    (51,100),
    (101,200),
    (201,300),
    (9999,9999)
):

    print(
        f"RANK {lo}-{hi}",
        int(
            (
                (ranks>=lo)&(ranks<=hi)
            ).sum()
        )
    )

for k in (30,50,100,300):

    np.savez_compressed(
        S/f"tune_top{k}_ce_ready.npz",
        indices=ix,
        global_indices=gix,
        gold=gold,
        ids=ids[:,:k],
        mask=mask[:,:k],
        retrieval_scores=retrieval[:,:k],
        ce_scores=ce[:,:k],
        cached=cached[:,:k],
        pending=pending[:,:k]
    )

(S/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("\n===== V120A FINISHED =====")
print("CPU ONLY")
print("NO TRAINING")
print("NO GPU INFERENCE")
print("TUNE ONLY")
print("NO HOLDOUT TUNING")
print("OUTPUT",S)
print("ELAPSED",round(time.time()-started,2))
