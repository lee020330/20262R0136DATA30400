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
from itertools import product
import numpy as np

O = Path("outputs")
S = O / "expanded_fusion_v98"
S.mkdir(exist_ok=True)
started = time.time()

with np.load(O/"expanded_ce_v97/results_1000.npz") as z:
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    gold = z["gold"].copy()
    ix = z["indices"].copy()
    cached = z["cached"].astype(bool)
    ce = z["scores"].copy()
    anchor = z["anchor_scores"].copy()
    base = z["baseline"].copy()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["tune_indices"])
    assert np.array_equal(gold, z["gold"][ix])
    assert not np.intersect1d(ix,z["holdout_indices"]).size

assert ids.shape == (1000,200)
assert np.isfinite(ce[mask]).all()
assert np.isfinite(anchor[cached]).all()
assert np.array_equal(mask,ids>=0)

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

def aligned(path,key):
    with np.load(O/path) as z:
        indices = z["indices"]
        assert len(np.unique(indices)) == len(indices)
        lookup = {
            int(v):j for j,v in enumerate(indices)
        }
        order = [lookup[int(v)] for v in vi[ix]]
        assert np.array_equal(z["gold"][order],gold)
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

with np.load(
    O/"reviewwise_score_v26/validation_results.npz"
) as z:
    assert np.array_equal(gold,z["gold"][ix])
    v26 = z["predictions"][ix].copy()
    v26_ids = z["ids"][ix].copy()
    v26_mask = z["mask"][ix].astype(bool)
    v26_scores = z["stack_scores"][ix].copy()

with np.load(
    O/"hybrid_retrieval_v73/top200_preserve_tune.npz"
) as z:
    assert np.array_equal(ix,z["indices"])
    assert np.array_equal(gold,z["gold"])
    hybrid = np.where(z["mask"],z["ids"],-1)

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
        for k in (1,5,10,20,50,100,150,200)
        if k<=pred.shape[1]
    }

base_hit = hits(base)

assert abs(base_hit.mean()-.717)<1e-8
assert abs(hits(ids,200).mean()-.966)<1e-8

new_gold = (
    (ids==gold[:,None]) & mask & ~cached
).any(1)

assert new_gold.sum()==34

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

def ranks_from_scores(scores,valid):
    order = np.argsort(
        -np.where(valid,scores,-np.inf),
        axis=1,
        kind="stable"
    )

    ranks = np.argsort(order,axis=1)+1

    return np.where(valid,ranks,np.inf)

def source_ranking(source_ids,source_mask,source_scores):
    order = np.argsort(
        -np.where(source_mask,source_scores,-np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(
        source_ids,order,axis=1
    )

    valid = np.take_along_axis(
        source_mask,order,axis=1
    )

    return np.where(valid,pred,-1)

v26_full = source_ranking(
    v26_ids,v26_mask,v26_scores
)

r_anchor = ranks_from_list(base)
r_extended = ranks_from_list(ids)
r_ce = ranks_from_scores(ce,mask)
r_oldce = ranks_from_scores(ce,cached)

r_bert = ranks_from_list(bert)
r_bert66 = ranks_from_list(bert66)
r_tfidf = ranks_from_list(tfidf)
r_v26 = ranks_from_list(v26)
r_v26full = ranks_from_list(v26_full)
r_hybrid = ranks_from_list(hybrid)

assert np.array_equal(
    ranking(1/(30+r_extended))[:,:100],
    base
)

def report(name,pred):
    h = hits(pred)

    print(
        name,metrics(pred),
        "gain",int((h&~base_hit).sum()),
        "loss",int((~h&base_hit).sum()),
        "new_gold_top10",int((h&new_gold).sum()),
        flush=True
    )

print("ALIGNMENT PASSED")
print("TUNE ONLY")
report("V92 BASELINE",base)
report("V97 CE ONLY",ranking(ce))
report("V96 EXTENDED BASELINE",ids)

records = []
best = None

def trial(score,config):
    global best

    score = np.where(mask,score,-np.inf)
    pred = ranking(score)
    h = hits(pred)

    info = {
        **config,
        **metrics(pred),
        "gain":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum()),
        "new_gold_top10":int((h&new_gold).sum())
    }

    records.append(info)

    key = (
        info["R10"],
        info["R5"],
        info["R1"]
    )

    if best is None or key>best[0]:
        best = (
            key,info.copy(),
            pred.copy(),score.copy()
        )
        print("NEW BEST",info,flush=True)

trial(
    1/(30+r_extended),
    {"method":"V92_original"}
)

print("\n===== EXPANDED RRF =====")

for k in (10,30,60):

    c = 1/(k+r_ce)
    b = 1/(k+r_bert)
    b66 = 1/(k+r_bert66)
    t = 1/(k+r_tfidf)
    v = 1/(k+r_v26)
    h = 1/(k+r_hybrid)

    for wb,wt,wv,wh in product(
        (0.25,0.5,1.0),
        (0.0,0.25,0.5),
        (0.25,0.5,1.0),
        (0.25,0.5,1.0)
    ):
        score = (
            c+wb*b+wt*t+wv*v+wh*h
        )

        trial(score,{
            "method":"expanded_rrf",
            "k":k,
            "bert":wb,
            "tfidf":wt,
            "v26":wv,
            "hybrid":wh
        })

print("\n===== RESIDUAL FUSION =====")

for k in (10,30,60):

    a = 1/(k+r_extended)
    c = 1/(k+r_ce)
    b = 1/(k+r_bert)
    b66 = 1/(k+r_bert66)
    t = 1/(k+r_tfidf)
    h = 1/(k+r_hybrid)
    v = 1/(k+r_v26full)

    signals = {
        "ce":c,
        "bert":b,
        "dual_bert":.5*b+.5*b66,
        "hybrid":h,
        "tfidf":t,
        "v26full":v,
        "ce_bert":.5*c+.5*b,
        "ce_hybrid":.5*c+.5*h,
        "ce_dual":.5*c+.25*b+.25*b66,
        "multi":(
            .45*c+.25*b+.1*b66+.1*t+.1*h
        )
    }

    for name,sig in signals.items():

        for w in (
            .025,.05,.1,.2,.3,.5,1.,2.
        ):
            trial(a+w*sig,{
                "method":"residual",
                "signal":name,
                "k":k,
                "weight":w
            })

print("\n===== BOUNDARY PROMOTION =====")

for k in (10,30,60):

    a = 1/(k+r_extended)
    c = 1/(k+r_ce)
    b = 1/(k+r_bert)
    h = 1/(k+r_hybrid)

    signals = {
        "ce":c,
        "ce_bert":.6*c+.4*b,
        "ce_hybrid":.6*c+.4*h,
        "multi":.5*c+.3*b+.2*h
    }

    for protected,end in product(
        (0,3,5,7),
        (30,50,100,200)
    ):

        eligible = (
            (r_extended>protected)
            & (
                (r_extended<=end)
                | (~cached)
            )
            & mask
        )

        for name,sig in signals.items():

            for w in (.1,.25,.5,1.,2.):

                score = a.copy()

                score[eligible] += (
                    w*sig[eligible]
                )

                if protected>0:
                    keep = (
                        r_extended<=protected
                    )
                    score[keep] += 10.

                trial(score,{
                    "method":"boundary",
                    "signal":name,
                    "k":k,
                    "protected":protected,
                    "end":end,
                    "weight":w
                })

print("\n===== CE RANK CALIBRATION =====")

for k in (10,30,60):

    a = 1/(k+r_extended)
    c = 1/(k+r_ce)
    oldc = 1/(k+r_oldce)
    b = 1/(k+r_bert)
    h = 1/(k+r_hybrid)

    for wc,wb,wh in product(
        (.05,.1,.25,.5,1.),
        (0.,.1,.25,.5),
        (0.,.1,.25,.5)
    ):
        for penalty in (
            0.,.1,.25,.5
        ):
            score = (
                a
                +wc*(c-oldc)
                +wb*b
                +wh*h
                -penalty*np.where(
                    cached,0.,1/(k+10)
                )
            )

            trial(score,{
                "method":"ce_calibration",
                "k":k,
                "ce":wc,
                "bert":wb,
                "hybrid":wh,
                "new_penalty":penalty
            })

_,info,pred,score = best

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    gold=gold,
    ids=ids,
    mask=mask,
    cached=cached,
    scores=score,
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

print("\n===== V98 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x["R10"],
        -x["R5"],
        -x["R1"]
    )
)[:15]:
    print(r)

print("\n===== V98 ERROR ANALYSIS =====")

hit_matrix = pred==gold[:,None]

ranks = np.where(
    hit_matrix.any(1),
    hit_matrix.argmax(1)+1,
    9999
)

for lo,hi in (
    (1,5),(6,10),(11,12),(13,15),
    (16,20),(21,30),(31,50),
    (51,100),(101,200),(9999,9999)
):
    print(
        f"Rank {lo}-{hi}:",
        int(((ranks>=lo)&(ranks<=hi)).sum())
    )

report("V98 FINAL",pred)

print("TOTAL TRIALS",len(records))
print("V98 BEST",json.dumps(info))
print("ELAPSED",round(time.time()-started,2))
print("OUTPUT",S)
print("V98 FINISHED - TUNE ONLY")
