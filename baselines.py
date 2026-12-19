"""Baseline submissions required by the report (CPU, ~5 min). No review text is printed.

  bm25          : BM25 (k1 1.2, b 0.75) of the 5 concatenated reviews against catalog text, computed here
  v14 / v58 / v71: top-10 of the stored first-stage rankings (outputs/test_retrieval_v119)
  ltr_stacking  : learned stacking ranker (outputs/test_semantic_v178, full_stacking_ranked)
Each CSV: outputs/baselines_v275/<name>/2023100019_final.csv
Usage: python baselines.py
"""
from pathlib import Path
import html
import json
import random
import re
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

random.seed(42)
np.random.seed(42)
ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "baselines_v275"
T0 = time.perf_counter()


def read(p):
    t = p.read_text(encoding="utf-8-sig")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return [json.loads(x) for x in t.splitlines() if x.strip()]


def clean(x):
    if isinstance(x, list):
        return " ".join(map(clean, x))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[\[VIDEOID:.*?\]\]", " ", html.unescape(str(x or "")))).strip()


pids = [str(p) for p in read(O / "product_ids.json")]
pid_set = set(pids)
ref = np.load(O / "test_semantic_v178/test_results.npz", allow_pickle=False)
qids = ref["query_ids"].astype(str)


def write(name, top):
    """top: (NQ, >=10) array of product indices or item-id strings, best first."""
    rows = []
    for q, row in zip(qids, top):
        items = []
        for p in row:
            it = str(p) if str(p) in pid_set else pids[int(p)]
            if it not in items:
                items.append(it)
            if len(items) == 10:
                break
        assert len(items) == 10, f"{name}: fewer than 10 distinct products for {q}"
        rows.append(q + "," + ",".join(items))
    path = OUT / name / "2023100019_final.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("query_id," + ",".join(f"item_id_{i}" for i in range(1, 11)) + "\n" + "\n".join(rows) + "\n",
                    encoding="utf-8")
    print(f"  wrote {path.relative_to(ROOT)}", flush=True)


# ------------------------------------------------------------------ stored rankings
for name, f, key in (("v14", "test_retrieval_v119/V14_test.npz", "predictions"),
                     ("v58", "test_retrieval_v119/V58_test.npz", "predictions"),
                     ("v71", "test_retrieval_v119/V71_test.npz", "predictions"),
                     ("ltr_stacking", "test_semantic_v178/test_results.npz", "full_stacking_ranked")):
    z = np.load(O / f, allow_pickle=False)
    assert np.array_equal(z["query_ids"].astype(str), qids), f"{name}: query order differs"
    write(name, z[key])

# ------------------------------------------------------------------ BM25 from scratch
catalog = {str(r["item_id"]): r for r in read(ROOT / "data/catalog.json")}
docs = [" ".join(clean(catalog[p].get(f, "")) for f in ("title", "store", "features", "description")) for p in pids]
tq_path = ROOT / "data/test_queries.json"
if not tq_path.exists():
    tq_path = next(p for p in (ROOT / "data").rglob("*test*quer*.json*"))
tq = read(tq_path)
tq = {str(r["query_id"]): r for r in (list(tq.values()) if isinstance(tq, dict) else tq)}
queries = [" ".join(clean(r.get("title", "")) + " " + clean(r.get("text", ""))
                    for r in tq[q]["reviews"] if isinstance(r, dict)) for q in qids]

K1, B = 1.2, 0.75
vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-z0-9][a-z0-9]+\b",
                      min_df=2, dtype=np.float32)
tf = vec.fit_transform(docs).tocsr()
df = np.diff(tf.tocsc().indptr)
idf = np.log1p((tf.shape[0] - df + 0.5) / (df + 0.5)).astype(np.float32)
dl = np.asarray(tf.sum(1)).ravel()
tf = tf.tocoo()
den = tf.data + K1 * (1 - B + B * dl[tf.row] / dl.mean())
WT = sparse.csr_matrix((tf.data * (K1 + 1) / den * idf[tf.col], (tf.row, tf.col)), shape=tf.shape).T.tocsr()
Q = vec.transform(queries).tocsr()
Q.data = np.minimum(Q.data, 3.0)                       # cap repeated query terms
top = np.zeros((len(qids), 10), dtype=np.int64)
for s in range(0, len(qids), 500):
    S = (Q[s:s + 500] @ WT).toarray()
    part = np.argpartition(-S, 10, axis=1)[:, :10]
    top[s:s + 500] = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), axis=1), 1)
write("bm25", top)
print(f"done in {(time.perf_counter() - T0) / 60:.1f} min")
