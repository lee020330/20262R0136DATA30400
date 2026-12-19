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

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

started = time.time()
O = Path("outputs")
S = O/"test_retrieval_v119"
S.mkdir(exist_ok=True)

assert torch.cuda.is_available()

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

rows = read("data/test_queries.json")
pids = read(O/"product_ids.json")

assert len(rows)==19858
assert len(pids)==50000

qids = np.asarray([
    str(r["query_id"]) for r in rows
])

assert len(np.unique(qids))==len(rows)

run = O/"retriever_dual_v71/20261127231946216912"

assert read(run/"best.json")["model"]=="V71"

tok = AutoTokenizer.from_pretrained(
    O/"supervised_retriever_rebuilt",
    local_files_only=True
)

model = AutoModel.from_pretrained(
    run/"query_encoder",
    local_files_only=True
).cuda().eval()

P = F.normalize(
    torch.from_numpy(
        np.load(run/"product_embeddings.npy")
    ).float().cuda(),
    dim=-1
)

assert len(P)==len(pids)

ix = np.arange(
    16 if a.smoke else len(rows)
)

print("GPU QUERY INFERENCE ONLY")
print("NO TRAINING")
print("NO PRODUCT REENCODING")
print("QUERIES",len(ix))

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

@torch.inference_mode()
def search(mode,n):
    out=[]
    for j in range(0,len(ix),a.batch):
        b=tok.pad([prepare(rows[int(i)],mode,n) for i in ix[j:j+a.batch]],padding=True,return_tensors='pt')
        assert b['input_ids'].shape[1]<=n<=model.config.max_position_embeddings
        b={k:v.cuda() for k,v in b.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            h=model(**b).last_hidden_state
        m=b['attention_mask'].unsqueeze(-1); q=F.normalize((h.float()*m).sum(1)/m.sum(1).clamp_min(1),dim=-1)
        out.append((q@P.T).topk(300,dim=1).indices.cpu().numpy())
    return np.concatenate(out)



pred = search("balanced",512)

assert pred.shape==(len(ix),300)
assert ((pred>=0)&(pred<len(pids))).all()
assert all(len(np.unique(r))==300 for r in pred)

name = (
    "V71_test_smoke.npz"
    if a.smoke
    else "V71_test.npz"
)

np.savez_compressed(
    S/name,
    query_ids=qids[ix],
    indices=ix,
    predictions=pred.astype(np.int32)
)

print("OUTPUT",S/name)
print("SHAPE",pred.shape)
print("ELAPSED",round(time.time()-started,2))
print("V119C FINISHED")
