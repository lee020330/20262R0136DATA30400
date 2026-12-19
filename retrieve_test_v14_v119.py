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
from tqdm import tqdm

started = time.time()

O = Path("outputs")
D = O/"supervised_retriever_rebuilt"
S = O/"test_retrieval_v119"
S.mkdir(exist_ok=True)

assert torch.cuda.is_available()

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def textify(v):
    if v is None:
        return ""
    if isinstance(v,list):
        return " ".join(map(textify,v))
    if isinstance(v,dict):
        return " ".join(map(textify,v.values()))
    return str(v)

def review_text(r):
    if not isinstance(r,dict):
        return textify(r)

    fields=(
        "title","summary","text",
        "reviewText","review_text","body"
    )

    parts=[
        textify(r.get(k))
        for k in fields
        if r.get(k)
    ]

    return " ".join(parts) if parts else textify(r)

def query_text(row):
    return " ".join(
        review_text(r)
        for r in row["reviews"]
    )[:3500]

pids=read(O/"product_ids.json")
rows=read("data/test_queries.json")
train=read("data/train_gold.json")

vi=np.asarray(
    read(O/"data_split.json")["val_indices"]
)

assert len(pids)==50000
assert len(rows)==19858
assert len(vi)==2000

qids=np.asarray([
    str(r["query_id"]) for r in rows
])

assert len(np.unique(qids))==len(rows)

tok=AutoTokenizer.from_pretrained(
    D,local_files_only=True
)

model=AutoModel.from_pretrained(
    D,local_files_only=True
).cuda().eval()

P=torch.from_numpy(
    np.load(D/"product_embeddings.npy")
).float().cuda()

assert P.shape[0]==len(pids)
assert torch.isfinite(P).all()

@torch.inference_mode()
def encode(batch):
    tokens=tok(
        [query_text(r) for r in batch],
        padding=True,
        truncation=True,
        max_length=320,
        return_tensors="pt"
    ).to("cuda")

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        h=model(**tokens).last_hidden_state

    h=h.float()
    m=tokens["attention_mask"].unsqueeze(-1)

    return F.normalize(
        (h*m).sum(1)/m.sum(1).clamp_min(1),
        dim=-1
    )

print("===== V14 REPRODUCTION CHECK =====")

Q=encode([train[int(i)] for i in vi[:64]])

old_emb=np.load(
    D/"val_query_embeddings.npy"
)[:64]

similarity=(
    Q.cpu().numpy()*old_emb
).sum(1)

old_pred=np.load(
    D/"val_top100.npy"
)[:64]

pred=(Q@P.T).topk(
    100,dim=1
).indices.cpu().numpy()

overlap100=np.mean([
    len(set(a)&set(b))/100
    for a,b in zip(pred,old_pred)
])

overlap10=np.mean([
    len(set(a[:10])&set(b[:10]))/10
    for a,b in zip(pred,old_pred)
])

print("EMBEDDING COSINE",float(similarity.mean()))
print("TOP100 OVERLAP",overlap100)
print("TOP10 OVERLAP",overlap10)

assert similarity.min()>.999
assert overlap100>=.99
assert overlap10>=.99

print("REPRODUCTION PASSED")
print("NO TRAINING")
print("NO PRODUCT REENCODING")

N=len(rows)

pred=np.empty((N,100),np.int32)
scores=np.empty((N,100),np.float32)

progress=S/"V14_test_progress.npz"
completed=0

if progress.exists():

    with np.load(progress) as z:

        assert np.array_equal(
            z["query_ids"],qids
        )

        completed=int(z["completed"])
        pred[:completed]=z["predictions"]
        scores[:completed]=z["scores"]

    print("RESUMED QUERIES",completed)

def checkpoint(n):

    tmp=S/"V14_test_progress.tmp.npz"

    np.savez_compressed(
        tmp,
        query_ids=qids,
        completed=n,
        predictions=pred[:n],
        scores=scores[:n]
    )

    for attempt in range(20):
        try:
            tmp.replace(progress)
            return
        except PermissionError:
            if attempt==19:
                raise
            time.sleep(.5)

try:

    for start in tqdm(
        range(completed,N,64),
        desc="V14 Test Retrieval"
    ):

        end=min(start+64,N)

        q=encode(rows[start:end])

        top=(q@P.T).topk(100,dim=1)

        pred[start:end]=(
            top.indices.cpu().numpy()
        )

        scores[start:end]=(
            top.values.cpu().numpy()
        )

        completed=end

        if end%640==0:
            checkpoint(completed)

except KeyboardInterrupt:

    checkpoint(completed)
    print("INTERRUPTED - PROGRESS SAVED")
    raise SystemExit(130)

checkpoint(N)

assert pred.shape==(19858,100)
assert np.isfinite(scores).all()
assert ((pred>=0)&(pred<50000)).all()

assert np.all(
    np.diff(np.sort(pred,axis=1),axis=1)>0
)

np.savez_compressed(
    S/"V14_test.npz",
    query_ids=qids,
    indices=np.arange(N),
    predictions=pred,
    scores=scores
)

print("OUTPUT",S/"V14_test.npz")
print("SHAPE",pred.shape)
print("ELAPSED",round(time.time()-started,2))
print("V119E-3 FINISHED")
