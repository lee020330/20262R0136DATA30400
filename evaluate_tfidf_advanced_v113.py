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
import gc
import time
from pathlib import Path
from itertools import product

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

started = time.time()

O = Path("outputs")
S = O / "tfidf_advanced_v113"
S.mkdir(parents=True, exist_ok=True)

def read(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def textify(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return " ".join(map(textify, v))
    if isinstance(v, dict):
        return " ".join(map(textify, v.values()))
    return str(v)

rows = read("data/train_gold.json")
catalog = read("data/catalog.json")
pids = read(O / "product_ids.json")

mp = {
    str(p): i
    for i, p in enumerate(pids)
}

cat = {
    str(x["item_id"]): x
    for x in catalog
}

assert set(cat) == set(mp)

with np.load(
    O / "expanded_fusion_v98/best_tune.npz"
) as z:
    ix = z["indices"].copy()
    gold = z["gold"].copy()
    base = z["predictions"].copy()
    base_ids = z["ids"].copy()
    base_mask = z["mask"].astype(bool)

vi = np.load(
    O / "multi_review_attention_v16/val_indices.npy"
)

with np.load(
    O / "hybrid_retrieval_v15/pool_top300.npz"
) as z:
    tune = z["tune_indices"]
    hold = z["holdout_indices"]

assert np.array_equal(ix, tune)
assert not np.intersect1d(ix, hold).size

global_ix = vi[ix]

check_gold = np.asarray([
    mp[str(rows[int(i)]["item_id"])]
    for i in global_ix
])

assert np.array_equal(check_gold, gold)

queries = [
    " ".join(
        textify(r.get("text", ""))
        for r in rows[int(i)]["reviews"]
    )
    for i in global_ix
]

titles = [
    textify(cat[str(p)].get("title"))
    for p in pids
]

features = [
    textify(cat[str(p)].get("features"))
    for p in pids
]

N = len(queries)
P = len(pids)
K = 300

def hits(pred, k):
    return (
        pred[:, :k] == gold[:, None]
    ).any(axis=1)

base_hit = hits(base, 10)

base_pool_hit = (
    (base_ids == gold[:, None]) & base_mask
).any(axis=1)

assert abs(base_hit.mean() - .719) < 1e-8

print("ALIGNMENT PASSED")
print("PRODUCTS", P)
print("QUERIES", N)
print("V98 BASELINE", base_hit.mean())
print("CPU ONLY")
print("TUNE ONLY")

records = []
best = None
best_recovery = None
best_coverage = None

def topk(s):

    threshold = np.partition(s, -K)[-K]

    above = np.flatnonzero(s > threshold)
    ties = np.flatnonzero(s == threshold)

    ix2 = np.concatenate([
        above,
        ties[:K-len(above)]
    ])

    order = np.lexsort(
        (ix2, -s[ix2])
    )

    ix2 = ix2[order]

    return ix2, s[ix2]

def metrics(pred):

    h = hits(pred, 10)
    coverage = hits(pred, 300)

    return {
        **{
            f"R{k}": float(hits(pred, k).mean())
            for k in (1, 5, 10, 20, 50, 100, 200, 300)
        },
        "recover_v98": int(
            (h & ~base_hit).sum()
        ),
        "new_outside_v98_pool": int(
            (coverage & ~base_pool_hit).sum()
        ),
        "oracle_with_v98": float(
            (h | base_hit).mean()
        )
    }

def trial(pred, scores, cfg):

    global best
    global best_recovery
    global best_coverage

    info = {
        **cfg,
        **metrics(pred)
    }

    records.append(info)

    key = (
        info["R10"],
        info["R100"],
        info["R300"]
    )

    rkey = (
        info["recover_v98"],
        info["R10"]
    )

    ckey = (
        info["new_outside_v98_pool"],
        info["R300"]
    )

    if best is None or key > best[0]:

        best = (
            key,
            info.copy(),
            pred.copy(),
            scores.copy()
        )

        print("NEW BEST R10", info, flush=True)

    if best_recovery is None or rkey > best_recovery[0]:

        best_recovery = (
            rkey,
            info.copy(),
            pred.copy(),
            scores.copy()
        )

        print("NEW BEST RECOVERY", info, flush=True)

    if best_coverage is None or ckey > best_coverage[0]:

        best_coverage = (
            ckey,
            info.copy(),
            pred.copy(),
            scores.copy()
        )

        print("NEW BEST COVERAGE", info, flush=True)

    print("RESULT", info, flush=True)

def build(docs, analyzer, ngram, binary=False):

    kwargs = dict(
        analyzer=analyzer,
        ngram_range=ngram,
        min_df=2,
        max_features=250000,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=not binary,
        binary=binary,
        norm="l2",
        dtype=np.float32
    )

    if analyzer == "word":
        kwargs["token_pattern"] = r"(?u)\b\w+\b"

    vec = TfidfVectorizer(**kwargs)

    D = vec.fit_transform(docs)
    Q = vec.transform(queries)

    print(
        "MATRIX",
        analyzer,
        ngram,
        D.shape,
        "NNZ", D.nnz,
        flush=True
    )

    return Q.tocsr(), D.T.tocsr()

def search(Q, D, name):

    pred = np.empty((N, K), np.int32)
    scores = np.empty((N, K), np.float32)

    for start in tqdm(
        range(0, N, 32),
        desc=name
    ):

        end = min(start + 32, N)

        raw = (
            Q[start:end] @ D
        ).toarray()

        for j, s in enumerate(raw):

            pp, vv = topk(s)

            pred[start+j] = pp
            scores[start+j] = vv

    return pred, scores

configs = [
    ("word", (1, 1)),
    ("word", (1, 2)),
    ("word", (1, 3)),
    ("char_wb", (2, 4)),
    ("char_wb", (3, 5)),
    ("char_wb", (4, 6)),
    ("char", (3, 5))
]

all_predictions = {}

word_best = None
char_best = None

for analyzer, ng in configs:

    for binary in (False, True):

        name = (
            analyzer
            + "_" + str(ng[0])
            + "_" + str(ng[1])
            + "_binary" + str(binary)
        )

        print("\n===== CONFIG", name, "=====")

        Q, D = build(
            titles,
            analyzer,
            ng,
            binary
        )

        pred, score = search(Q, D, name)

        cfg = {
            "field": "title",
            "analyzer": analyzer,
            "ngram": ng,
            "binary": binary
        }

        trial(pred, score, cfg)

        all_predictions[name] = pred.copy()

        m = metrics(pred)

        key = (
            m["R10"],
            m["R100"]
        )

        candidate = (
            key,
            name,
            analyzer,
            ng,
            binary
        )

        if analyzer == "word":

            if word_best is None or key > word_best[0]:
                word_best = candidate

        else:

            if char_best is None or key > char_best[0]:
                char_best = candidate

        del Q, D, pred, score
        gc.collect()

print("\n===== BEST WORD =====")
print(word_best)

print("\n===== BEST CHAR =====")
print(char_best)

_, _, wa, wn, wb = word_best
_, _, ca, cn, cb = char_best

print("\n===== FIELD AND HYBRID SEARCH =====")

Qw, Dw = build(titles, wa, wn, wb)
Qc, Dc = build(titles, ca, cn, cb)

Qf, Df = build(
    features,
    wa,
    wn,
    wb
)

weights = list(product(
    (0., .25, .5, .75, 1.),
    (0., .05, .1, .25)
))

hybrid_pred = {
    w: np.empty((N, K), np.int32)
    for w in weights
}

hybrid_scores = {
    w: np.empty((N, K), np.float32)
    for w in weights
}

for start in tqdm(
    range(0, N, 16),
    desc="Hybrid TFIDF"
):

    end = min(start+16, N)

    sw = (
        Qw[start:end] @ Dw
    ).toarray()

    sc = (
        Qc[start:end] @ Dc
    ).toarray()

    sf = (
        Qf[start:end] @ Df
    ).toarray()

    for wc, wf in weights:

        raw = (
            (1-wc)*sw
            + wc*sc
            + wf*sf
        )

        for j, s in enumerate(raw):

            pp, vv = topk(s)

            hybrid_pred[(wc, wf)][start+j] = pp
            hybrid_scores[(wc, wf)][start+j] = vv

for wc, wf in weights:

    trial(
        hybrid_pred[(wc, wf)],
        hybrid_scores[(wc, wf)],
        {
            "method": "word_char_field_hybrid",
            "word_ngram": wn,
            "word_binary": wb,
            "char_analyzer": ca,
            "char_ngram": cn,
            "char_binary": cb,
            "char_weight": wc,
            "feature_weight": wf
        }
    )

def save(name, result):

    _, info, pred, scores = result

    np.savez_compressed(
        S / f"{name}.npz",
        indices=ix,
        global_indices=global_ix,
        gold=gold,
        predictions=pred,
        scores=scores
    )

    (S / f"{name}.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )

save("best_tune", best)
save("best_recovery_tune", best_recovery)
save("best_coverage_tune", best_coverage)

(S / "trials.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\n===== V113 TOP 10 =====")

for r in sorted(
    records,
    key=lambda x: (
        -x["R10"],
        -x["R100"],
        -x["R300"]
    )
)[:10]:

    print(r)

print("\n===== V113 FINAL =====")
print("V58 REFERENCE R10", .467)
print("V113 BEST R10", best[1])
print("V113 BEST RECOVERY", best_recovery[1])
print("V113 BEST COVERAGE", best_coverage[1])
print("TOTAL TRIALS", len(records))
print("ELAPSED", time.time()-started)
print("OUTPUT", S)
print("V113 FINISHED - TUNE ONLY")
