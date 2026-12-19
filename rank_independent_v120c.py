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
D=O/"independent_ranking_v120"
S=O/"independent_ranker_v120c"
S.mkdir(exist_ok=True)

records=[]
best=None

for K in (30,50):

    print("\n===== TOP",K,"=====")

    with np.load(
        D/f"tune_top{K}_ce_ready.npz"
    ) as z:

        ids=z["ids"].copy()
        gold=z["gold"].copy()
        ix=z["indices"].copy()
        mask=z["mask"].astype(bool)
        ce=z["ce_scores"].copy()
        retrieval=z["retrieval_scores"].copy()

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

    pos=np.broadcast_to(
        np.arange(1,K+1),
        ids.shape
    ).astype(np.float32)

    cr=ranks(ce)

    cn=norm(ce)
    rn=norm(retrieval)

    base_hit=(
        ids[:,:10]==gold[:,None]
    ).any(1)

    y=(ids==gold[:,None]).astype(int)

    def ranking(s):

        order=np.argsort(
            -s,axis=1,kind="stable"
        )

        return np.take_along_axis(
            ids,order,axis=1
        )

    def trial(name,pred,config):

        global best

        h=(
            pred[:,:10]==gold[:,None]
        ).any(1)

        result={
            "budget":K,
            "method":name,
            **config,
            "R1":float(
                (pred[:,0]==gold).mean()
            ),
            "R5":float(
                (pred[:,:5]==gold[:,None])
                .any(1).mean()
            ),
            "R10":float(h.mean()),
            "gain":int((h&~base_hit).sum()),
            "loss":int((~h&base_hit).sum())
        }

        records.append(result)

        key=(result["R10"],result["R5"])

        if best is None or key>best[0]:

            best=(
                key,
                result.copy(),
                pred.copy(),
                ids.copy(),
                gold.copy(),
                ix.copy()
            )

            print("NEW BEST",result)

    trial("hybrid_only",ids,{})

    trial("ce_only",ranking(ce),{})

    for k in (10,20,30,60):

        for w in (.1,.25,.5,1.,2.,4.):

            score=(
                1/(k+pos)
                +w/(k+cr)
            )

            trial(
                "rrf",
                ranking(score),
                {"k":k,"weight":w}
            )

    for w in (.1,.25,.5,1.,2.,4.):

        trial(
            "score_fusion",
            ranking(rn+w*cn),
            {"weight":w}
        )

    for protect in (0,3,5,7):

        for w in (.25,.5,1.,2.):

            score=(
                1/(20+pos)
                +w/(20+cr)
            )

            pred=ranking(score)

            if protect:

                for i in range(N):

                    front=ids[i,:protect]
                    keep=set(front)

                    rest=[
                        p for p in pred[i]
                        if p not in keep
                    ]

                    pred[i]=np.r_[front,rest]

            trial(
                "boundary_rrf",
                pred,
                {
                    "protect":protect,
                    "weight":w
                }
            )

    F=np.stack([
        ce,
        cn,
        ce-ce.max(1,keepdims=True),
        cr/K,
        1/(1+cr),
        retrieval,
        rn,
        pos/K,
        1/(1+pos),
        1/(20+cr),
        1/(20+pos),
        cr-pos,
        np.abs(cr-pos),
        np.broadcast_to(
            ce.std(1,keepdims=True),
            ce.shape
        ),
        np.broadcast_to(
            retrieval.std(1,keepdims=True),
            retrieval.shape
        )
    ],axis=-1).astype(np.float32)

    assert np.isfinite(F).all()

    oof=np.zeros(
        (N,K),np.float32
    )

    seen=np.zeros(N,bool)

    cv=KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for fold,(tr,va) in enumerate(
        cv.split(ids),1
    ):

        model=lgb.LGBMRanker(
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

        model.fit(
            F[tr].reshape(-1,F.shape[-1]),
            y[tr].ravel(),
            group=[K]*len(tr)
        )

        oof[va]=model.predict(
            F[va].reshape(-1,F.shape[-1])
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

        h=(
            p==gold[va,None]
        ).any(1).mean()

        print("FOLD",fold,"R10",h)

    assert seen.all()

    trial(
        "oof_lambdamart",
        ranking(oof),
        {}
    )

    sr=ranks(oof)

    for w in (.25,.5,1.,2.,4.):

        score=(
            1/(20+pos)
            +.5/(20+cr)
            +w/(20+sr)
        )

        trial(
            "oof_lambdamart_fusion",
            ranking(score),
            {"weight":w}
        )

    np.savez_compressed(
        S/f"top{K}_features.npz",
        indices=ix,
        ids=ids,
        gold=gold,
        mask=mask,
        features=F,
        labels=y,
        ce=ce,
        retrieval=retrieval,
        oof_scores=oof
    )

    print("\n===== TOP",K,"BEST RESULTS =====")

    subset=[
        r for r in records
        if r["budget"]==K
    ]

    subset=sorted(
        subset,
        key=lambda r:(
            -r["R10"],-r["R5"]
        )
    )

    for r in subset[:10]:
        print(json.dumps(r))

    final_model=lgb.LGBMRanker(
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

    final_model.fit(
        F.reshape(-1,F.shape[-1]),
        y.ravel(),
        group=[K]*N
    )

    final_model.booster_.save_model(
        str(S/f"top{K}_ranker.txt")
    )

_,cfg,pred,bids,bgold,bix=best

np.savez_compressed(
    S/"best_tune.npz",
    indices=bix,
    gold=bgold,
    ids=bids,
    predictions=pred
)

(S/"best.json").write_text(
    json.dumps(cfg,indent=2),
    encoding="utf-8"
)

(S/"trials.json").write_text(
    json.dumps(records,indent=2),
    encoding="utf-8"
)

print("\n===== V120C FINAL =====")
print(json.dumps(cfg,indent=2))
print("TOTAL TRIALS",len(records))
print("ELAPSED",round(time.time()-started,2))
print("OUTPUT",S)
print("CPU ONLY")
print("NO GPU INFERENCE")
print("TUNE ONLY")
print("NO HOLDOUT TUNING")
print("V120C FINISHED")
