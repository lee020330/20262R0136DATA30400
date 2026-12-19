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

started = time.time()

O = Path("outputs")
S = O / "sparse_fusion_v114"
S.mkdir(parents=True, exist_ok=True)

with np.load(O/"expanded_fusion_v98/best_tune.npz") as z:
    ix = z["indices"].copy()
    gold = z["gold"].copy()
    ids = z["ids"].copy()
    mask = z["mask"].astype(bool)
    base = z["predictions"].copy()

vi = np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

with np.load(O/"hybrid_retrieval_v15/pool_top300.npz") as z:
    assert np.array_equal(ix, z["tune_indices"])
    assert not np.intersect1d(ix,z["holdout_indices"]).size

gix = vi[ix]
N = len(ix)

def hits(p,k=10):
    return (p[:,:k]==gold[:,None]).any(1)

def metrics(p):
    return {
        f"R{k}":float(hits(p,k).mean())
        for k in (1,5,10,20,50,100,200,300)
        if k<=p.shape[1]
    }

base_hit = hits(base)

base_pool = (
    (ids==gold[:,None]) & mask
).any(1)

assert abs(base_hit.mean()-.719)<1e-8

print("V98 BASELINE",metrics(base))
print("CPU ONLY")
print("NO TRAINING")
print("TUNE ONLY")

def load_predictions(path):

    with np.load(path) as z:

        if "predictions" not in z:
            raise ValueError("missing predictions")

        if "gold" not in z or "indices" not in z:
            raise ValueError("missing alignment metadata")

        p = z["predictions"].copy()
        gi = z["gold"].copy()

        source = (
            z["global_indices"].copy()
            if "global_indices" in z
            else z["indices"].copy()
        )

        targets = (
            [gix] if "global_indices" in z
            else [ix,gix]
        )

    if p.ndim!=2 or p.shape[1]<10:
        raise ValueError("invalid predictions")

    if not np.issubdtype(p.dtype,np.integer):
        raise ValueError("noninteger predictions")

    if len(source)!=len(p) or len(gi)!=len(p):
        raise ValueError("invalid row count")

    if len(np.unique(source))!=len(source):
        raise ValueError("duplicate query indices")

    lookup = {int(v):j for j,v in enumerate(source)}

    for target in targets:

        if not all(int(v) in lookup for v in target):
            continue

        order = np.array([
            lookup[int(v)] for v in target
        ])

        if np.array_equal(gi[order],gold):
            return p[order].astype(np.int32)

    raise ValueError("alignment failed")

models = {}
sources = {}

def add(name,path):

    if not path.is_file():
        print("MISSING",path)
        return

    try:
        p = load_predictions(path)
    except Exception as e:
        print("SKIPPED",path,str(e))
        return

    if (p>=50000).any():
        print("SKIPPED INVALID PRODUCT ID",path)
        return

    if any(
        np.array_equal(p,q)
        for q in models.values()
    ):
        print("DUPLICATE",name,path)
        return

    models[name] = p
    sources[name] = str(path)

    h = hits(p)

    covered = (
        p==gold[:,None]
    ).any(1)

    print(
        "LOADED",name,metrics(p),
        "recover",int((h&~base_hit).sum()),
        "outside_pool",int(
            (covered&~base_pool).sum()
        ),
        flush=True
    )

add(
    "V58",
    O/"tfidf_wordchar_v58/best_tune.npz"
)

for tag in (
    "best_tune",
    "best_recovery_tune",
    "best_coverage_tune"
):
    add(
        "V113_"+tag,
        O/"tfidf_advanced_v113"/(tag+".npz")
    )

for version in (111,112):

    folders = sorted(
        p for p in O.iterdir()
        if p.is_dir()
        and "bm25" in p.name.lower()
        and f"v{version}" in p.name.lower()
    )

    files = []

    for folder in folders:

        files.extend(
            p for p in folder.rglob("*.npz")
            if (
                "best" in p.stem.lower()
                or "tune" in p.stem.lower()
            )
            and "holdout" not in str(p).lower()
            and "smoke" not in str(p).lower()
        )

    if not files:
        print("NO BM25 FILES",version)

    for j,path in enumerate(sorted(set(files))):

        add(f"V{version}_{j}",path)

assert len(models)>=2

print("MODEL COUNT",len(models))

names = list(models)

print("\n===== UNION DIAGNOSTICS =====")

union_hit = base_pool.copy()
oracle = base_hit.copy()

for name,p in models.items():

    union_hit |= (
        p==gold[:,None]
    ).any(1)

    oracle |= hits(p)

print("V98 COVERAGE",base_pool.mean())
print("SPARSE UNION COVERAGE",union_hit.mean())
print("NEW COVERAGE",int(
    (union_hit&~base_pool).sum()
))
print("TOP10 ORACLE",oracle.mean())

def build_union():

    rows = []

    for i in range(N):

        seen = set()
        row = []

        for source in (
            [ids[i,mask[i]]]
            + [models[n][i] for n in names]
        ):

            for x in source:

                x = int(x)

                if x>=0 and x not in seen:
                    seen.add(x)
                    row.append(x)

        rows.append(row)

    width = max(map(len,rows))

    u = np.full((N,width),-1,np.int32)

    for i,row in enumerate(rows):
        u[i,:len(row)] = row

    return u

union = build_union()
umask = union>=0

def ranks(rows,candidates,valid):

    out = np.full(
        candidates.shape,np.inf,np.float32
    )

    for i in range(N):

        lookup = {}

        for rank,p in enumerate(rows[i],1):

            if p>=0:
                lookup.setdefault(int(p),rank)

        for j in np.flatnonzero(valid[i]):

            out[i,j] = lookup.get(
                int(candidates[i,j]),np.inf
            )

    return out

uranks = {
    n:ranks(models[n],union,umask)
    for n in names
}

records = []
best_sparse = None

def rank_scores(score,candidates,valid):

    order = np.argsort(
        -np.where(valid,score,-np.inf),
        axis=1,
        kind="stable"
    )

    pred = np.take_along_axis(
        candidates,order,axis=1
    )

    return pred

def sparse_trial(score,cfg):

    global best_sparse

    pred = rank_scores(
        score,union,umask
    )[:,:300]

    h = hits(pred)

    info = {
        **cfg,
        **metrics(pred),
        "recover":int((h&~base_hit).sum()),
        "loss":int((~h&base_hit).sum()),
        "new_outside_pool":int(
            (hits(pred,300)&~base_pool).sum()
        )
    }

    key = (
        info["R10"],
        info["R100"],
        info["R300"]
    )

    records.append(info)

    if best_sparse is None or key>best_sparse[0]:

        best_sparse = (
            key,info.copy(),pred.copy()
        )

        print("NEW BEST SPARSE",info,flush=True)

families = {}

for n in names:
    family = n.split("_")[0]
    families.setdefault(family,[]).append(n)

for k in (10,30,60):

    signals = {
        n:1/(k+uranks[n])
        for n in names
    }

    for n in names:

        sparse_trial(
            signals[n],
            {"method":"single","model":n,"k":k}
        )

    group = {
        f:np.mean(
            [signals[n] for n in ns],
            axis=0
        )
        for f,ns in families.items()
    }

    sparse_trial(
        np.mean(list(group.values()),axis=0),
        {"method":"family_equal","k":k}
    )

    for f in group:

        for w in (.25,.5,1.,2.):

            score = sum(group.values())
            score = score+w*group[f]

            sparse_trial(
                score,
                {
                    "method":"family_weighted",
                    "family":f,
                    "weight":w,
                    "k":k
                }
            )

_,sparse_info,sparse_pred = best_sparse

print("\n===== SPARSE BEST =====")
print(sparse_info)

np.savez_compressed(
    S/"best_sparse_tune.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    predictions=sparse_pred
)

print("\n===== V98 RESIDUAL FUSION =====")

assert base.shape[1]>=10

base_valid = base>=0

br = ranks(base,base,base_valid)

signals = {
    n:ranks(models[n],base,base_valid)
    for n in names
}

signals["SPARSE_FUSION"] = ranks(
    sparse_pred,base,base_valid
)

baseline = metrics(base)

best = (
    (
        baseline["R10"],
        baseline["R5"],
        baseline["R1"]
    ),
    {
        "method":"V98",
        **baseline,
        "gain":0,
        "loss":0
    },
    base.copy()
)

fusion_records = []

for k in (10,30,60):

    anchor = 1/(k+br)

    for name,r in signals.items():

        signal = 1/(k+r)

        for w,protected,end in product(
            (.025,.05,.1,.2,.35,.5,1.),
            (0,3,5,7),
            (20,30,50,100,200)
        ):

            if end>base.shape[1]:
                continue

            score = (
                anchor[:,protected:end]
                + w*signal[:,protected:end]
            )

            mid = rank_scores(
                score,
                base[:,protected:end],
                base_valid[:,protected:end]
            )

            pred = base.copy()
            pred[:,protected:end] = mid

            h = hits(pred)

            info = {
                "method":"residual_rrf",
                "signal":name,
                "k":k,
                "weight":w,
                "protected":protected,
                "end":end,
                **metrics(pred),
                "gain":int((h&~base_hit).sum()),
                "loss":int((~h&base_hit).sum())
            }

            fusion_records.append(info)

            key = (
                info["R10"],
                info["R5"],
                info["R1"]
            )

            if key>best[0]:

                best = (
                    key,info.copy(),pred.copy()
                )

                print("NEW BEST FINAL",info,flush=True)

_,info,pred = best

np.savez_compressed(
    S/"best_tune.npz",
    indices=ix,
    global_indices=gix,
    gold=gold,
    predictions=pred,
    ids=ids,
    mask=mask
)

(S/"best.json").write_text(
    json.dumps(info,indent=2),
    encoding="utf-8"
)

(S/"sources.json").write_text(
    json.dumps(sources,indent=2),
    encoding="utf-8"
)

(S/"sparse_trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

(S/"fusion_trials.json").write_text(
    json.dumps(fusion_records,indent=2),
    encoding="utf-8"
)

print("\n===== V114 TOP 10 =====")

for r in sorted(
    fusion_records,
    key=lambda x:(
        -x["R10"],
        -x["R5"],
        -x["R1"]
    )
)[:10]:
    print(r)

print("\n===== V114 FINAL =====")
print("MODELS",names)
print("V98 BASELINE",baseline)
print("BEST SPARSE",sparse_info)
print("BEST FINAL",info)
print("UNION COVERAGE",float(union_hit.mean()))
print("TOP10 ORACLE",float(oracle.mean()))
print("TOTAL TRIALS",len(records)+len(fusion_records))
print("ELAPSED",time.time()-started)
print("OUTPUT",S)
print("V114 FINISHED - TUNE ONLY")
