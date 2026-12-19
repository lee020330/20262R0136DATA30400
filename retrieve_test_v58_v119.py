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
import gc
import time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

started = time.time()
O = Path("outputs")
S = O/"test_retrieval_v119"
S.mkdir(exist_ok=True)

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def clean(x):
    if isinstance(x,list):
        return " ".join(map(clean,x))

    return re.sub(
        r"\s+"," ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

rows = read("data/test_queries.json")
pids = list(map(str,read(O/"product_ids.json")))

cat = {
    str(x["item_id"]):x
    for x in read("data/catalog.json")
}

assert len(rows)==19858
assert len(pids)==len(cat)==50000
assert set(pids)==set(cat)

qids = np.asarray([
    str(r["query_id"]) for r in rows
])

assert len(np.unique(qids))==len(rows)

fields = [
    "title","store",
    "features","description"
]

weights = (4,1,2,1)

cfg = read(
    O/"tfidf_wordchar_v58/best.json"
)

alpha = cfg["alpha"]

assert alpha==.25

docs = [
    " ".join(
        clean(cat[p].get(k))
        for k in fields
    )
    for p in pids
]

joint = [
    " ".join(
        clean(r.get("text"))
        for r in row["reviews"]
    )
    for row in rows
]

params = {
    "word":dict(
        ngram_range=(1,2),
        strip_accents="unicode"
    ),
    "char":dict(
        analyzer="char_wb",
        ngram_range=(3,5),
        strip_accents="unicode"
    )
}

Q = {}
M = {}

for name,kw in params.items():

    print("BUILD INDEX",name,flush=True)

    vec = TfidfVectorizer(
        **kw,
        sublinear_tf=True,
        min_df=2,
        dtype=np.float32,
        max_features=400000
    )

    vec.fit(docs)
    Q[name] = vec.transform(joint)

    M[name] = []

    for field in fields:

        print("FIELD",name,field,flush=True)

        mat = vec.transform([
            clean(cat[p].get(field))
            for p in pids
        ]).T.tocsr()

        M[name].append(mat)

    del vec
    gc.collect()

pred = np.empty(
    (len(rows),100),np.int32
)

progress = S/"V58_test_progress.npz"
completed = 0

if progress.exists():
    with np.load(progress) as z:

        assert np.array_equal(
            z["query_ids"],qids
        )

        completed = int(z["completed"])
        pred[:completed] = z["predictions"]

    print("RESUMED QUERIES",completed)

def checkpoint(n):

    tmp = S/"V58_test_progress.tmp.npz"

    np.savez_compressed(
        tmp,
        query_ids=qids,
        completed=n,
        predictions=pred[:n]
    )

    for attempt in range(20):

        try:
            tmp.replace(progress)
            return

        except PermissionError:
            if attempt==19:
                raise

            time.sleep(.5)

print("CPU ONLY")
print("FIXED ALPHA",alpha)
print("NO PARAMETER SEARCH")
print("NO FULL SCORE MATRIX ON DISK")

for start in tqdm(
    range(completed,len(rows),16),
    desc="V58 Test Retrieval"
):

    end = min(start+16,len(rows))

    score = {}

    for name in ("word","char"):

        values = np.zeros(
            (end-start,len(pids)),
            np.float32
        )

        for w,mat in zip(weights,M[name]):

            values += (
                Q[name][start:end]@mat
            ).toarray()*(w/sum(weights))

        score[name] = values

    raw = (
        (1-alpha)*score["word"]
        +alpha*score["char"]
    )

    pred[start:end] = np.argsort(
        -raw,axis=1,kind="stable"
    )[:,:100]

    if end%320==0:
        checkpoint(end)

checkpoint(len(rows))

assert pred.shape==(19858,100)
assert ((pred>=0)&(pred<50000)).all()
assert all(len(np.unique(r))==100 for r in pred)

np.savez_compressed(
    S/"V58_test.npz",
    query_ids=qids,
    indices=np.arange(len(rows)),
    predictions=pred
)

print("OUTPUT",S/"V58_test.npz")
print("SHAPE",pred.shape)
print("ELAPSED",round(time.time()-started,2))
print("V119D FINISHED")
