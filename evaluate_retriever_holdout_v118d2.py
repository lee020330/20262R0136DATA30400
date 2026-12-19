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
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

started = time.time()

O = Path("outputs")
S = O / "retriever_holdout_v118d2"
S.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

rows = read("data/train_gold.json")
pids = read(O / "product_ids.json")

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:

    tune = z["tune_indices"].copy()
    hold = z["holdout_indices"].copy()
    gold = z["gold"][hold].copy()

assert not np.intersect1d(tune, hold).size

vt = vi[hold]

assert len(vt) == 1000

assert np.array_equal(
    gold,
    np.array([
        mp[str(rows[int(i)]["item_id"])]
        for i in vt
    ])
)

def reviews(r):
    return [' '.join(str(x[k]) for k in ('title','summary','text','reviewText','review_text','body') if x.get(k)) for x in r['reviews']]

def prepare(r,mode,n):
    rr=reviews(r); joined=' '.join(rr)
    if mode!='balanced':
        return tok(joined[:3500] if mode=='baseline' else joined,truncation=True,max_length=n)
    parts=[tok.encode(t,add_special_tokens=False,truncation=True,max_length=n) for t in rr]
    budget=n-tok.num_special_tokens_to_add(pair=False)
    if not parts: return tok('',max_length=n,truncation=True)
    # Round-robin allocation redistributes unused budget from short reviews.
    sizes=[0]*len(parts)
    while budget:
        active=False
        for j,p in enumerate(parts):
            if sizes[j]<len(p) and budget:
                sizes[j]+=1; budget-=1; active=True
        if not active: break
    ids=[t for p,k in zip(parts,sizes) for t in p[:k]]
    return tok.prepare_for_model(ids,add_special_tokens=True,return_attention_mask=True,return_token_type_ids=True)

def enc(model,ix,review=None):
    t=tok.pad([prepare(rows[int(i)],'balanced',512) for i in ix],padding=True,return_tensors='pt')
    assert t['input_ids'].shape[1]<=512<=model.config.max_position_embeddings
    t={k:v.cuda() for k,v in t.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()): h=model(**t).last_hidden_state
    m=t['attention_mask'].unsqueeze(-1); return F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
@torch.no_grad()
def search(model,ix,bs=32,anchors=False):
    model.eval(); out=[]; emb=[]
    for i in range(0,len(ix),bs):
        q=enc(model,ix[i:i+bs]); out.append((q@P.T).topk(300,dim=1).indices.cpu().numpy())
        if anchors: emb.append(q.cpu().numpy())
    return np.concatenate(out), np.concatenate(emb) if anchors else None


runs = {
    "V87_0": "20261128191235929006",
    "V87_1": "20261128191833076162"
}

def evaluate(pred):

    return {
        f"R{k}": float(
            (pred[:, :k] == gold[:, None])
            .any(1).mean()
        )
        for k in (1, 5, 10, 20, 50, 100, 200, 300)
    }

print("ALIGNMENT PASSED")
print("GPU QUERY INFERENCE ONLY")
print("NO PRODUCT REENCODING")
print("NO TRAINING")
print("NO PARAMETER SEARCH")

for name, run in runs.items():

    folder = O / "retriever_inbatch_v87" / run

    config = read(folder / "best.json")

    assert config["model"] == "V87"

    tok = AutoTokenizer.from_pretrained(
        folder / "query_encoder",
        local_files_only=True
    )

    model = AutoModel.from_pretrained(
        folder / "query_encoder",
        local_files_only=True
    ).cuda().eval()

    P = torch.from_numpy(
        np.load(folder / "product_embeddings.npy")
    ).float().cuda()

    assert P.shape[0] == len(pids)
    assert torch.isfinite(P).all()

    assert torch.allclose(
        P.norm(dim=-1),
        torch.ones(
            len(P), device="cuda"
        ),
        atol=1e-4,
        rtol=1e-4
    )

    with np.load(
        folder / "tune_predictions.npz"
    ) as z:

        pilot_indices = z["indices"][:16].copy()
        pilot_reference = z["after"][:16].copy()

    pilot, _ = search(
        model, pilot_indices, bs=16
    )

    agreement = float(
        (
            pilot[:, :10]
            == pilot_reference[:, :10]
        ).mean()
    )

    print(
        name,
        "PILOT TOP10 AGREEMENT",
        agreement,
        flush=True
    )

    assert agreement >= .98

    pred, _ = search(
        model, vt, bs=16
    )

    assert pred.shape == (1000, 300)

    assert (
        (pred >= 0) & (pred < len(pids))
    ).all()

    np.savez_compressed(
        S / f"{name}_holdout.npz",
        indices=vt,
        global_indices=vt,
        gold=gold,
        predictions=pred
    )

    print(
        name,
        "HOLDOUT",
        evaluate(pred),
        flush=True
    )

    del model, P

    torch.cuda.empty_cache()

print("ELAPSED", round(time.time()-started, 2))
print("OUTPUT", S)
print("V118D-2B FINISHED")
