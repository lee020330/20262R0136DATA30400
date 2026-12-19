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
import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from tqdm import tqdm

started=time.time()

O=Path("outputs")
S=O/"independent_ce_v121c"
S.mkdir(exist_ok=True)

assert torch.cuda.is_available()

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def text(x):
    if isinstance(x,list):
        return " ".join(map(text,x))

    return re.sub(
        r"\s+"," ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

rows=read("data/train_gold.json")
pids=read(O/"product_ids.json")

cat={
    p["item_id"]:p
    for p in read("data/catalog.json")
}

mp={p:i for i,p in enumerate(pids)}

assert len(mp)==len(cat)==50000
assert set(mp)==set(cat)

vi=np.load(
    O/"multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O/"hybrid_retrieval_v15/pool_top300.npz"
) as z:
    tune=z["tune_indices"].copy()
    hold=z["holdout_indices"].copy()
    vg=z["gold"].copy()

assert not np.intersect1d(tune,hold).size

modelpath=O/"reviewwise_v25/best"

tok=AutoTokenizer.from_pretrained(
    modelpath,
    local_files_only=True
)

model=AutoModelForSequenceClassification.from_pretrained(
    modelpath,
    num_labels=1,
    local_files_only=True
).cuda().eval()

def enc(x,n):
    return tok.encode(
        x,
        add_special_tokens=False,
        truncation=True,
        max_length=n
    )

def revs(row):

    v=[
        text(r.get("text",""))
        for r in row["reviews"]
        if isinstance(r,dict)
    ]

    return [x for x in v if x][:5] or [""]

qcache={}
pcache={}

def qtokens(i):

    i=int(i)

    if i not in qcache:

        qcache[i]=[
            enc(r,160)
            for r in revs(rows[i])
        ]

    return qcache[i]

def ptokens(i):

    i=int(i)

    if i not in pcache:

        x=cat[pids[i]]

        title=enc(
            text(x.get("title")),64
        )

        rest=enc(
            " ".join(
                text(x.get(k))
                for k in (
                    "store",
                    "features",
                    "description"
                )
            ),
            125-len(title)
        )

        pcache[i]=(
            title+[tok.sep_token_id]+rest
        )

    return pcache[i]

@torch.inference_mode()
def score_candidates(global_idx,candidates):

    rr=qtokens(global_idx)
    n=len(rr)
    result=[]

    chunk=max(1,32//n)

    for start in range(
        0,len(candidates),chunk
    ):

        cc=candidates[start:start+chunk]
        items=[]

        for pid in cc:

            p=ptokens(pid)

            for q in rr:

                x=tok.build_inputs_with_special_tokens(
                    q,p
                )

                items.append(dict(
                    input_ids=x,
                    attention_mask=[1]*len(x),
                    token_type_ids=tok.create_token_type_ids_from_sequences(
                        q,p
                    )
                ))

        b={
            k:v.cuda()
            for k,v in tok.pad(
                items,
                padding=True,
                return_tensors="pt"
            ).items()
        }

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_bf16_supported()
        ):

            value=model(**b).logits.float()

        value=value.reshape(
            len(cc),n
        )

        score=(
            .5*value.mean(-1)
            +.5*value.max(-1).values
        )

        result.extend(
            score.cpu().numpy().tolist()
        )

    return np.asarray(
        result,np.float32
    )

specs=[
    (
        "tune",
        tune,
        O/"independent_ranking_v120/tune_top100_ce_ready.npz"
    ),
    (
        "holdout",
        hold,
        O/"independent_ranker_v120d/holdout_top300_ce_ready.npz"
    )
]

report={}
computed=0

for label,expected_ix,path in specs:

    print("\n===== SPLIT",label,"=====")

    with np.load(path) as z:

        ids=z["ids"][:,:100].copy()

        mask=z["mask"][:,:100].astype(bool)

        scores=z["ce_scores"][:,:100].copy()

        retrieval=z[
            "retrieval_scores"
        ][:,:100].copy()

        gold=z["gold"].copy()
        ix=z["indices"].copy()
        gix=z["global_indices"].copy()

    assert ids.shape==(1000,100)
    assert mask.all()

    assert np.array_equal(
        expected_ix,ix
    )

    assert np.array_equal(
        vi[ix],gix
    )

    assert np.array_equal(
        vg[ix],gold
    )

    assert np.array_equal(
        gold,
        [
            mp[rows[int(i)]["item_id"]]
            for i in gix
        ]
    )

    cached=mask&np.isfinite(scores)
    pending=mask&~cached

    print("CACHED",int(cached.sum()))
    print("PENDING",int(pending.sum()))

    print("===== CACHE VALIDATION =====")

    errors=[]

    for i in range(8):

        jj=np.flatnonzero(cached[i])[:6]

        actual=score_candidates(
            gix[i],
            ids[i,jj]
        )

        err=np.abs(
            actual-scores[i,jj]
        )

        errors.extend(err.tolist())

    maxerr=max(errors,default=0.)

    print("CACHE MAX ERROR",maxerr)

    print(
        "CACHE MEAN ERROR",
        float(np.mean(errors))
    )

    assert maxerr<=1e-4

    print("CACHE VALIDATION PASSED")

    missing_rows=np.flatnonzero(
        pending.any(1)
    )

    for i in tqdm(
        missing_rows,
        desc=label+" Missing CE"
    ):

        jj=np.flatnonzero(pending[i])

        values=score_candidates(
            gix[i],
            ids[i,jj]
        )

        assert np.isfinite(values).all()

        scores[i,jj]=values

    assert np.isfinite(scores[mask]).all()

    out=S/f"{label}_top100.npz"

    np.savez_compressed(
        out,
        indices=ix,
        global_indices=gix,
        gold=gold,
        ids=ids,
        mask=mask,
        retrieval_scores=retrieval,
        ce_scores=scores
    )

    new=int(pending.sum())
    computed+=new

    report[label]={
        "cached":int(cached.sum()),
        "computed":new,
        "cache_max_error":maxerr,
        "total":int(mask.sum())
    }

    print("OUTPUT",out)
    print("SPLIT COMPLETE",label)

(S/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("\n===== V121C FINAL =====")
print(json.dumps(report,indent=2))
print("TOTAL NEW PAIRS",computed)
print("ELAPSED",round(time.time()-started,2))
print("GPU INFERENCE ONLY")
print("NO TRAINING")
print("NO PARAMETER SEARCH")
print("NO HOLDOUT TUNING")
print("V121C FINISHED")
