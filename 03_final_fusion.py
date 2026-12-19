"""Final fusion: first-stage reference + cross-encoder + review memory + time + era + dual softmax.

Inputs (see README): data/{train_gold,test_queries,catalog}.json, outputs/product_ids.json,
  outputs/test_semantic_v178/test_results.npz   first-stage candidates (top-100) + reference scores
  outputs/test_ce_v255/parts/*.npz              cross-encoder scores of those candidates (02_score_ce)
Output: outputs/final/2023100019_final.csv      (public LB 0.88256)

Score of candidate p for query q (every term is z-normalised inside the query):
  s = z(ref) + W_CE*z(CE)                                  two-stage ranking
    + BETA*bm25(q reviews, p's train reviews)              review memory      } only if p is a
    + GAMMA*time(q review dates, p's train review dates)   time match         } train product
    + RHO*rating(q mean rating, p's train mean rating)     rating match       } ("warm")
    + ETA*helpful(q mean log votes, p's train mean)        helpful-vote match }
    - BIAS                                                 constant offset    }
    + KAPPA*store_era(q dates | p's store)                 store activity     } only if p is not
    + LAM*product_era(q years | p's catalog text)          predicted era      } a train product ("cold")
then  global review memory: train products whose reviews stand out among the 50 nearest train
      instances (BM25 + time) get a bonus G*max(z - TAU, 0), even from outside the candidate list
and   dual softmax: s' = s/T - ALPHA*log(sum over queries of softmax_q(s/T))   (a product is the
      gold of at most one test instance, so products claimed by many queries are discounted).
CPU only, ~3 min. No review text is printed or written.
"""
from pathlib import Path
import html
import json
import random
import re
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier

random.seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "final"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.perf_counter()

W_CE, BETA, GAMMA, RHO, ETA = 2.0, 0.75, 1.5, 0.5, 1.0    # two-stage + warm signals (ETA = 0: LB 0.87269)
KAPPA, LAM = 1.5, 0.75                                # cold signals
BIAS = 2.0                                            # offset of train-product candidates (0: LB 0.87984)
G, TAU, OMEGA, M = 3.0, 3.0, 1.0, 50                  # global review memory
ALPHA, TEMP = 0.5, 2.0                                # dual softmax
K1, B = 1.2, 0.75                                     # BM25
MONTH, NM = 30.44, 400                                # store density: month bins
Y0, Y1 = 1998, 2024                                   # era model: year classes


def read(p):
    t = p.read_text(encoding="utf-8-sig")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return [json.loads(x) for x in t.splitlines() if x.strip()]


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def clean(x):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[\[VIDEOID:.*?\]\]", " ", html.unescape(str(x or "")))).strip()


def reviews(rec):
    return [r for r in rec["reviews"] if isinstance(r, dict)]


def text(rec):
    return " ".join(clean(r.get("title", "")) + " " + clean(r.get("text", "")) for r in reviews(rec))


def numbers(rec, field, scale=1.0):
    out = []
    for r in reviews(rec):
        try:
            out.append(float(r.get(field)) / scale)
        except (TypeError, ValueError):
            pass
    return np.array(out)


def z(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)


def zvec(v):
    return (v - v.mean()) / max(v.std(), 1e-8)


def time_gap(q_days, c_days):
    """median over query reviews of the distance (days) to the nearest candidate review"""
    return np.median(np.min(np.abs(q_days[:, None] - c_days[None, :]), 1)) if len(c_days) else 1e5


def time_match(q_days, c_days):
    """mean over query reviews of -log(1 + distance in days to the nearest candidate review)"""
    return -np.log1p(np.min(np.abs(q_days[:, None] - c_days[None, :]), 1)).mean() if len(c_days) else -np.log1p(1e5)


# ------------------------------------------------------------------ data
pids = read(O / "product_ids.json")
pid_of = {str(p): i for i, p in enumerate(pids)}
train = read(ROOT / "data/train_gold.json")
catalog = {str(r["item_id"]): r for r in read(ROOT / "data/catalog.json")}
train_pid = np.array([pid_of[str(r["item_id"])] for r in train])
row_of_pid = np.full(len(pids), -1)
row_of_pid[train_pid] = np.arange(len(train))
tr_days = [numbers(r, "timestamp", 86400000.0) for r in train]          # ms -> days
tr_rate = [numbers(r, "rating") for r in train]
tr_help = [np.log1p(np.maximum(numbers(r, "helpful_vote"), 0.0)) for r in train]

test = load(O / "test_semantic_v178/test_results.npz")
qids = test["query_ids"].astype(str)
order = np.argsort(-test["full_stacking_scores"], axis=1, kind="stable")
cand = np.take_along_axis(test["ids"].astype(np.int64), order, 1)
ref = np.take_along_axis(test["full_stacking_scores"].astype(float), order, 1)
parts = O / "test_ce_v255/parts"
ce = np.concatenate([np.concatenate([load(p)["ce"] for p in sorted(parts.glob(f"{g}_*.npz"))]) for g in ("A", "B100")],
                    axis=1).astype(float)
NQ, K = ce.shape
assert NQ == len(qids) and K == 100, "cross-encoder scores incomplete (run 02_score_ce.py)"
cand, ref = cand[:, :K], ref[:, :K]

tq = read(ROOT / "data/test_queries.json")
tq = {str(r["query_id"]): r for r in (list(tq.values()) if isinstance(tq, dict) else tq)}
q_text = [text(tq[q]) for q in qids]
q_days = [numbers(tq[q], "timestamp", 86400000.0) for q in qids]
q_rate = [numbers(tq[q], "rating") for q in qids]
q_help = [np.log1p(np.maximum(numbers(tq[q], "helpful_vote"), 0.0)) for q in qids]

warm = (cand >= 0) & (row_of_pid[np.maximum(cand, 0)] >= 0)             # candidate is a train product
cold = (cand >= 0) & ~warm
score = np.where(cand >= 0, z(ref) + W_CE * z(ce), -1e9)

# ------------------------------------------------------------------ review memory (BM25 over train reviews)
vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-z0-9][a-z0-9]+\b",
                      min_df=2, dtype=np.float32)
tf = vec.fit_transform([text(r) for r in train]).tocsr()
df = np.diff(tf.tocsc().indptr)
idf = np.log1p((len(train) - df + 0.5) / (df + 0.5)).astype(np.float32)
dl = np.asarray(tf.sum(1)).ravel()
tf = tf.tocoo()
den = tf.data + K1 * (1 - B + B * dl[tf.row] / max(dl.mean(), 1e-8))
Wm = sparse.csr_matrix((tf.data * (K1 + 1) / den * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
Q = vec.transform(q_text).tocsr()
Q.data[:] = 1.0
print(f"BM25 review memory ready ({time.perf_counter() - T0:.0f}s)", flush=True)

mem, tim, rat, hlp = np.zeros(cand.shape), np.zeros(cand.shape), np.zeros(cand.shape), np.zeros(cand.shape)
for i in range(NQ):
    m = warm[i]
    if m.sum() < 3:
        continue
    rows = row_of_pid[cand[i, m]]
    mem[i, m] = zvec(np.asarray((Wm[rows] @ Q[i].T).todense()).ravel())
    if len(q_days[i]):
        tim[i, m] = zvec(np.array([time_match(q_days[i], tr_days[r]) for r in rows]))
    if len(q_rate[i]):
        rat[i, m] = zvec(np.array([-abs(q_rate[i].mean() - tr_rate[r].mean()) if len(tr_rate[r]) else -4.0
                                   for r in rows]))
    if len(q_help[i]):
        hlp[i, m] = zvec(np.array([-abs(q_help[i].mean() - tr_help[r].mean()) if len(tr_help[r]) else -5.0
                                   for r in rows]))

# global memory: 50 nearest train instances by BM25, re-scored with time
WT = Wm.T.tocsr()
g_rows, g_bm = np.zeros((NQ, M), dtype=np.int64), np.zeros((NQ, M))
for s in range(0, NQ, 1000):
    S = (Q[s:s + 1000] @ WT).toarray()
    top = np.argpartition(-S, M, axis=1)[:, :M]
    ts = np.take_along_axis(S, top, 1)
    o = np.argsort(-ts, 1)
    g_rows[s:s + 1000] = np.take_along_axis(top, o, 1)
    g_bm[s:s + 1000] = np.take_along_axis(ts, o, 1)
g_time = np.zeros((NQ, M))
for i in range(NQ):
    if len(q_days[i]):
        g_time[i] = [-np.log1p(time_gap(q_days[i], tr_days[r])) for r in g_rows[i]]
g_z = z(z(g_bm) + OMEGA * z(g_time))
g_pid = train_pid[g_rows]

# ------------------------------------------------------------------ cold signals
store_of = np.array([re.sub(r"\s+", " ", str(catalog[str(p)].get("store") or "").strip().lower()) for p in pids])
M0 = int((np.concatenate(tr_days[:2000]) / MONTH).min()) - 60
by_store = {}
for r, p in enumerate(train_pid):
    if store_of[p]:
        by_store.setdefault(store_of[p], []).append((tr_days[r] / MONTH).astype(int))
kernel = np.exp(-0.5 * (np.arange(-24, 25) / 6.0) ** 2)                 # sigma = 6 months
dens = {}
for st, ms in by_store.items():
    if len(ms) >= 2:                                                    # stores with >= 2 train products
        h = np.convolve(np.bincount(np.clip(np.concatenate(ms) - M0, 0, NM - 1), minlength=NM).astype(float),
                        kernel, mode="same")
        dens[st] = np.log(h / h.sum() + 1e-4)


def year_of(days):
    return np.floor(1970 + days / 365.25).astype(int)


def prod_text(i):
    row = catalog[str(pids[i])]
    fields = [" ".join(map(clean, row.get(f))) if isinstance(row.get(f), list) else clean(row.get(f))
              for f in ("title", "store", "features", "description")]
    return " ".join(fields) + " storetok_" + store_of[i].replace(" ", "_")


t1 = time.perf_counter()
all_text = [prod_text(i) for i in range(len(pids))]
era_vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=150000,
                          token_pattern=r"(?u)\b\w[\w.\-]+\b")
Xp = era_vec.fit_transform([all_text[p] for p in train_pid])
idx, ys = [], []
for r in range(len(train)):                                             # one sample per (product, review year)
    for yv in np.clip(year_of(tr_days[r]), Y0, Y1) - Y0:
        idx.append(r)
        ys.append(int(yv))
clf = SGDClassifier(loss="log_loss", alpha=5e-6, max_iter=12, tol=None, random_state=42, n_jobs=-1)
clf.fit(Xp[np.array(idx)], np.array(ys))
NB = Y1 - Y0 + 1
P = np.full((len(pids), NB), 1e-6)
P[:, clf.classes_] += clf.predict_proba(era_vec.transform(all_text))
P /= P.sum(1, keepdims=True)
logP = np.log(P * 0.97 + 0.03 / NB)
print(f"product era model ready ({time.perf_counter() - t1:.0f}s)", flush=True)

sto, era = np.zeros(cand.shape), np.zeros(cand.shape)
for i in range(NQ):
    if len(q_days[i]) == 0:
        continue
    qm = np.clip((q_days[i] / MONTH).astype(int) - M0, 0, NM - 1)
    js = [j for j in np.where(cold[i])[0] if store_of[cand[i, j]] in dens]
    if len(js) >= 3:
        sto[i, js] = zvec(np.array([dens[store_of[cand[i, j]]][qm].mean() for j in js]))
    js = np.where(cold[i])[0]
    if len(js) >= 3:
        qb = np.clip(year_of(q_days[i]), Y0, Y1) - Y0
        era[i, js] = zvec(logP[cand[i, js]][:, qb].mean(1))

# ------------------------------------------------------------------ combine + global memory + dual softmax
score = score + BETA * mem + GAMMA * tim + RHO * rat + ETA * hlp + KAPPA * sto + LAM * era - BIAS * warm
packed = []
for i in range(NQ):
    sc = {int(c): float(f) for c, f in zip(cand[i], score[i]) if c >= 0 and f > -1e8}
    base = sorted(sc.values(), reverse=True)[min(9, len(sc) - 1)] - 1.0   # entry score for products outside the list
    for p, gz in zip(g_pid[i], g_z[i]):
        bonus = G * max(gz - TAU, 0.0)
        if bonus > 0:
            sc[int(p)] = sc.get(int(p), base) + bonus
    packed.append((np.fromiter(sc.keys(), dtype=np.int64), np.fromiter(sc.values(), dtype=float) / TEMP))
mass = np.zeros(len(pids))
for p_ids, v in packed:
    e = np.exp(v - v.max())
    mass[p_ids] += e / e.sum()
top = np.stack([p_ids[np.argsort(-(v - ALPHA * np.log(mass[p_ids] + 1e-3)), kind="stable")[:10]] for p_ids, v in packed])

path = OUT / "2023100019_final.csv"
path.write_text("query_id," + ",".join(f"item_id_{i}" for i in range(1, 11)) + "\n" +
                "\n".join(q + "," + ",".join(str(pids[p]) for p in row) for q, row in zip(qids, top)) + "\n",
                encoding="utf-8")
print(f"wrote {path.relative_to(ROOT)} ({NQ} rows) in {(time.perf_counter() - T0) / 60:.1f} min")
