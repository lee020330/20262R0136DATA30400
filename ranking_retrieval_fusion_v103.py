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
from pathlib import Path
from itertools import product
import json
import time
import numpy as np
from tqdm import tqdm

O = Path("outputs")
S = O / "retrieval_fusion_v103"
S.mkdir(parents=True, exist_ok=True)

started = time.time()

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    gold = z["gold"][tune].copy()

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

ix = vi[tune]

assert len(ix) == 1000
assert len(np.unique(ix)) == 1000
assert not np.intersect1d(ix, vi[hold]).size

def aligned(path, key="after"):
    with np.load(path) as z:
        indices = z["indices"]
        assert len(np.unique(indices)) == len(indices)

        lookup = {
            int(v): j
            for j,v in enumerate(indices)
        }

        order = [lookup[int(v)] for v in ix]

        assert np.array_equal(
            z["gold"][order], gold
        )

        pred = z[key][order].copy()

    assert pred.shape == (1000,300)
    assert ((pred >= 0) & (pred < 50000)).all()

    for row in pred:
        assert len(np.unique(row)) == 300

    print("ALIGNMENT PASSED", path, flush=True)

    return pred

def find_full(folder):
    matches = []

    for p in (O/folder).glob("*/best_tune.npz"):
        with np.load(p) as z:
            if (
                len(z["indices"]) == len(ix)
                and set(z["indices"].tolist())
                == set(ix.tolist())
            ):
                matches.append(p)

    assert len(matches) == 1, matches

    return matches[0]

models = {
    "V71": aligned(
        O/"retriever_dual_v71/20261127231946216912/tune_predictions.npz"
    ),
    "V66": aligned(
        O/"retriever_balanced_v66/20261127231121179859/best_tune.npz"
    ),
    "V101": aligned(
        find_full("multivector_bert_v101")
    ),
    "V102": aligned(
        find_full("field_retrieval_v102")
    )
}

names = list(models)
base = models["V71"]

def hits(pred,k=10):
    return (
        pred[:,:k] == gold[:,None]
    ).any(1)

def metrics(pred):
    return {
        f"R{k}":float(hits(pred,k).mean())
        for k in (1,5,10,20,50,100,200,300)
    }

base_hit = hits(base)

assert abs(metrics(base)["R10"]-.616) < 1e-8
assert abs(metrics(models["V101"])["R10"]-.629) < 1e-8
assert abs(metrics(models["V102"])["R10"]-.621) < 1e-8

print("\n===== BASELINES =====")

for name,pred in models.items():
    h = hits(pred)

    print(
        name,
        metrics(pred),
        "gain",int((h&~base_hit).sum()),
        "loss",int((~h&base_hit).sum()),
        flush=True
    )

print("\n===== COMPLEMENTARITY =====")

for k in (10,20,50,100,200,300):
    union_hit = np.logical_or.reduce([
        hits(p,k)
        for p in models.values()
    ])

    print(
        "UNION",k,
        "coverage",float(union_hit.mean()),
        "count",int(union_hit.sum())
    )

for name,pred in models.items():
    if name == "V71":
        continue

    for k in (10,100,300):
        h = hits(pred,k)
        b = hits(base,k)

        print(
            name,
            "TOP",k,
            "recover",int((h&~b).sum()),
            "loss",int((~h&b).sum())
        )

print("\n===== BUILDING UNION =====")

N = len(ix)
MAX = 300*len(names)

union_ids = np.full(
    (N,MAX),-1,dtype=np.int32
)

rank_matrix = np.full(
    (len(names),N,MAX),
    np.inf,
    dtype=np.float32
)

for i in tqdm(range(N),desc="Align candidates"):

    union = list(dict.fromkeys(
        int(p)
        for name in names
        for p in models[name][i]
    ))

    union_ids[i,:len(union)] = union

    lookup = {
        p:j for j,p in enumerate(union)
    }

    for m,name in enumerate(names):

        positions = [
            lookup[int(p)]
            for p in models[name][i]
        ]

        rank_matrix[m,i,positions] = np.arange(
            1,301,dtype=np.float32
        )

valid = union_ids >= 0

union_coverage = float(
    (union_ids == gold[:,None]).any(1).mean()
)

print("UNION COVERAGE",union_coverage)
print("MEAN UNION SIZE",valid.sum(1).mean())
print("TUNE ONLY")
print("NO GPU")
print("NO TRAINING")

records = []
best = None

def trial(pred,config):

    global best

    h = hits(pred)

    result = {
        **config,
        **metrics(pred),
        "gain":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum())
    }

    records.append(result)

    value = (
        result["R10"],
        result["R100"],
        result["R300"],
        result["R5"]
    )

    if best is None or value > best[0]:

        best = (
            value,
            result.copy(),
            pred.copy()
        )

        print(
            "NEW BEST",result,
            flush=True
        )

for name,pred in models.items():
    trial(pred,{"method":"single","model":name})

configs = list(product(
    (10,30,60),
    (0.,.25,.5),
    (.25,.5,1.,2.),
    (0.,.25,.5,1.)
))

rrf_cache = {
    k:1/(k+rank_matrix)
    for k in (10,30,60)
}

print("\n===== RRF FUSION =====")

for k,w66,w101,w102 in tqdm(
    configs,
    desc="V103 fusion"
):

    r = rrf_cache[k]

    score = (
        r[0]
        +w66*r[1]
        +w101*r[2]
        +w102*r[3]
    )

    score = np.where(
        valid,score,-np.inf
    )

    order = np.argsort(
        -score,
        axis=1,
        kind="stable"
    )[:,:300]

    pred = np.take_along_axis(
        union_ids,order,axis=1
    )

    trial(
        pred,
        {
            "method":"rrf",
            "k":k,
            "V71":1.,
            "V66":w66,
            "V101":w101,
            "V102":w102
        }
    )

_,info,pred = best

print("\n===== V103 TOP 15 =====")

for r in sorted(
    records,
    key=lambda x:(
        -x["R10"],
        -x["R100"],
        -x["R300"],
        -x["R5"]
    )
)[:15]:
    print(r)

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    gold=gold,
    before=base,
    after=pred,
    predictions=pred
)

np.savez_compressed(
    S/"union_candidates.npz",
    indices=ix,
    gold=gold,
    ids=union_ids,
    mask=valid,
    ranks=rank_matrix,
    models=np.array(names)
)

(S/"best.json").write_text(
    json.dumps(info,indent=2),
    encoding="utf-8"
)

(S/"trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

print("\n===== V103 FINAL =====")
print("V71 BASELINE",metrics(base))
print("V103 BEST",info)
print("UNION COVERAGE",union_coverage)
print("TOTAL TRIALS",len(records))
print("ELAPSED",time.time()-started)
print("OUTPUT",S)
print("V103 FINISHED - TUNE ONLY")
