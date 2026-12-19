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

import numpy as np
from scipy.special import softmax

O = Path("outputs")
S = O/"review_logits_v79"

with np.load(S/"review_logits.npz") as z:
    ids = z["ids"]
    mask = z["mask"].astype(bool)
    gold = z["gold"]
    ix = z["indices"]
    raw = z["logits"]
    counts = z["review_counts"]
    done = z["done"]

assert done.all(), "Run V79A full evaluation first"

with np.load(O/"hybrid_retrieval_v15/pool_top100.npz") as z:
    assert np.array_equal(ix,z["tune_indices"])
    assert not np.intersect1d(
        ix,z["holdout_indices"]
    ).size
    assert np.array_equal(gold,z["gold"][ix])

with np.load(O/"hybrid_ce_v74/results_1000.npz") as z:
    assert np.array_equal(ix,z["indices"])
    assert np.array_equal(ids,z["ids"])
    assert np.array_equal(mask,z["mask"])
    ref = z["scores"]

with np.load(O/"reviewwise_score_v26/validation_results.npz") as z:
    assert np.array_equal(gold,z["gold"][ix])
    v26 = z["predictions"][ix]

shape = ids.shape

def empty():
    return np.full(shape,-np.inf,dtype=np.float32)

features = {
    k:empty()
    for k in (
        "mean","max","min","median",
        "top2","top3","std"
    )
}

temperatures = (.1,.25,.5,1.,2.,4.)

soft = {t:empty() for t in temperatures}

for i in range(len(ids)):
    m = mask[i]
    n = int(counts[i])
    v = raw[i,m,:n]

    assert np.isfinite(v).all()

    sorted_v = np.sort(v,axis=1)[:,::-1]

    features["mean"][i,m] = v.mean(1)
    features["max"][i,m] = v.max(1)
    features["min"][i,m] = v.min(1)
    features["median"][i,m] = np.median(v,axis=1)
    features["top2"][i,m] = sorted_v[:,:2].mean(1)
    features["top3"][i,m] = sorted_v[:,:3].mean(1)
    features["std"][i,m] = v.std(1)

    for t in temperatures:
        w = softmax(v/t,axis=1)
        soft[t][i,m] = (w*v).sum(1)

def evaluate(score):
    assert np.isfinite(score[mask]).all()

    order = np.argsort(
        -np.where(mask,score,-np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(ids,order,axis=1)
    valid = np.take_along_axis(mask,order,axis=1)
    pred = np.where(valid,pred,-1)

    h = (pred[:,:10]==gold[:,None]).any(1)

    metrics = {
        f"R{k}":float(
            (pred[:,:k]==gold[:,None]).any(1).mean()
        )
        for k in (1,5,10,20,50,100)
    }

    return metrics,h,pred

reference,ref_hit,_ = evaluate(ref)
v26_hit = (v26==gold[:,None]).any(1)

print("V74 REFERENCE",reference)
print("V26 REFERENCE",float(v26_hit.mean()))

def combine(terms):
    score = empty()
    total = np.zeros(int(mask.sum()),dtype=np.float32)

    for weight,values in terms:
        if weight != 0:
            total += weight*values[mask]

    score[mask] = total

    return score

mean = features["mean"]
mx = features["max"]
std = features["std"]
top2 = features["top2"]
top3 = features["top3"]

original = combine([
    (.5,mean),(.5,mx)
])

rebuilt,rebuilt_hit,_ = evaluate(original)

print("REBUILT BASELINE",rebuilt)
print("BASELINE HIT AGREEMENT",
      float((ref_hit==rebuilt_hit).mean()))

records = []
best = None
best_score = None
best_pred = None

def trial(name,score):
    global best,best_score,best_pred

    metrics,h,pred = evaluate(score)

    result = {
        "name":name,
        **metrics,
        "gain":int((h&~ref_hit).sum()),
        "loss":int((~h&ref_hit).sum()),
        "gain_v26":int((h&~v26_hit).sum()),
        "loss_v26":int((~h&v26_hit).sum())
    }

    records.append(result)

    if best is None or (
        result["R10"],result["R5"],result["R1"]
    ) > (
        best["R10"],best["R5"],best["R1"]
    ):
        best = result
        best_score = score.copy()
        best_pred = pred.copy()

        print("NEW BEST",result,flush=True)

trial("original",original)

for k in ("mean","max","median","top2","top3"):
    trial(k,features[k])

for w in np.linspace(0,1,21):
    trial(
        f"meanmax_{w:.2f}",
        combine([(1-w,mean),(w,mx)])
    )

for k in ("top2","top3","median"):
    for w in (.1,.25,.5,.75,.9):
        trial(
            f"mean_{k}_{w}",
            combine([
                (1-w,mean),
                (w,features[k])
            ])
        )

for t in temperatures:
    trial(f"softmax_{t}",soft[t])

    for w in (.25,.5,.75):
        trial(
            f"softmax_mean_{t}_{w}",
            combine([
                (w,soft[t]),
                (1-w,mean)
            ])
        )

for w in (.0,.25,.5,.75,1.):
    for penalty in (.05,.1,.2,.3,.5):
        trial(
            f"consistency_{w}_{penalty}",
            combine([
                (1-w,mean),
                (w,mx),
                (-penalty,std)
            ])
        )

for w in (.25,.5,.75):
    for penalty in (.05,.1,.25):
        trial(
            f"top2_consistency_{w}_{penalty}",
            combine([
                (w,top2),
                (1-w,mean),
                (-penalty,std)
            ])
        )

print("\n===== V79 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x["R10"],-x["R5"],-x["R1"]
    )
)[:15]:
    print(r)

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    scores=best_score,
    predictions=best_pred
)

(S/"best_pooling.json").write_text(
    json.dumps(best,indent=2),
    encoding="utf-8"
)

(S/"pooling_trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

np.savez_compressed(
    S/"pooling_features.npz",
    indices=ix,
    ids=ids,
    mask=mask,
    gold=gold,
    **features
)

print("\nTOTAL TRIALS",len(records))
print("V79 BEST",best)
print("V79B FINISHED - TUNE ONLY")
