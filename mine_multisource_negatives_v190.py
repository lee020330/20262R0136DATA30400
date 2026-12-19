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

from pathlib import Path
import json
import time
import hashlib
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "multisource_negatives_v190"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 42
CHUNK = 256
DENSE_BATCH = 32
TOP = 100
NEGATIVES = 16

SOURCE_NAMES = [
    "tfidf",
    "bm25",
    "dense",
    "legacy"
]

assert torch.cuda.is_available()

device = torch.device("cuda")

def load(path):

    with np.load(
        path,
        allow_pickle=False
    ) as z:

        return {
            k: z[k]
            for k in z.files
        }

def read(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )

def atomic_save(path, **payload):

    tmp = path.with_suffix(
        ".tmp.npz"
    )

    np.savez_compressed(
        tmp,
        **payload
    )

    tmp.replace(path)

def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            data = f.read(
                8 * 1024 * 1024
            )

            if not data:
                break

            h.update(data)

    return h.hexdigest()

source = ROOT / (
    "evaluate_sparse_retrieval_v188_v189.py"
)

lexical_path = (
    O / "large_scale_lexical_v172"
    / "training_features.npz"
)

query_path = (
    O / "large_scale_dense_v173"
    / "all_query_embeddings.npz"
)

product_path = (
    O / "large_scale_dense_v173"
    / "full_product_embeddings.npz"
)

legacy_path = (
    O / "attention_ranker_v16"
    / "hard_negatives.npy"
)

indices_path = (
    O / "multi_review_attention_v16"
    / "train_indices.npy"
)

gold_path = (
    O / "multi_review_attention_v16"
    / "train_gold.npy"
)

required = [
    source,
    lexical_path,
    query_path,
    product_path,
    legacy_path,
    indices_path,
    gold_path,
    ROOT / "data/train_gold.json",
    O / "product_ids.json",
    O / "attribute_bm25_v164/bm25_index.joblib"
]

for path in required:

    assert path.exists(), (
        f"Missing: {path}"
    )

manifest = {
    "seed": SEED,
    "chunk": CHUNK,
    "top": TOP,
    "negatives": NEGATIVES,
    "inputs": {
        str(p.relative_to(ROOT)): sha(p)
        for p in required
    },
    "script": sha(
        Path(__file__).resolve()
    )
}

manifest_path = OUT / "manifest.json"

if manifest_path.exists():

    assert read(
        manifest_path
    ) == manifest, (
        "Input or script changed"
    )

else:

    assert not list(
        OUT.glob("part_*.npz")
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2
        ),
        encoding="utf-8"
    )

print("===== V190 REUSE SPARSE SEARCH =====")

code = source.read_text(
    encoding="utf-8-sig"
)

marker = (
    'print("\\n===== TUNE FULL CORPUS RETRIEVAL =====")'
)

assert code.count(marker) == 1

prefix = code.split(
    marker,
    1
)[0]

ns = {
    "__file__": str(source),
    "__name__": "__v190_sparse__"
}

exec(
    compile(
        prefix,
        str(source),
        "exec"
    ),
    ns
)

ns["TOP"] = TOP

configs = ns["CONFIGS"]

tfidf_config = configs[
    "tfidf_field_title"
]

bm25_config = configs[
    "bm25_control"
]

records = read(
    ROOT / "data/train_gold.json"
)

pids = read(
    O / "product_ids.json"
)

train_groups = np.load(
    indices_path,
    allow_pickle=False
).reshape(-1)

train_gold = np.load(
    gold_path,
    allow_pickle=False
).reshape(-1)

legacy = np.load(
    legacy_path,
    allow_pickle=False
)

lex = load(lexical_path)

qcache = load(query_path)

pcache = load(product_path)

groups = lex[
    "groups"
].reshape(-1)

sizes = lex[
    "sizes"
].reshape(-1)

assert len(groups) == 18000

assert np.all(sizes == 32)

old_candidates = lex[
    "candidate_ids"
].reshape(
    len(groups),
    32
)

old_labels = lex[
    "labels"
].reshape(
    len(groups),
    32
)

assert np.all(
    old_labels.sum(axis=1) == 1
)

gold = old_candidates[
    np.arange(len(groups)),
    old_labels.argmax(axis=1)
]

assert len(train_groups) == len(
    train_gold
) == len(legacy)

assert len(
    np.unique(train_groups)
) == len(train_groups)

train_lookup = {
    int(g): i
    for i, g in enumerate(
        train_groups
    )
}

legacy_rows = np.asarray([
    train_lookup[int(g)]
    for g in groups
])

assert np.array_equal(
    train_gold[legacy_rows],
    gold
)

legacy = legacy[
    legacy_rows
]

assert np.array_equal(
    pcache["product_ids"],
    np.arange(len(pids))
)

assert len(
    np.unique(qcache["groups"])
) == len(qcache["groups"])

query_lookup = {
    int(g): i
    for i, g in enumerate(
        qcache["groups"]
    )
}

query_rows = np.asarray([
    query_lookup[int(g)]
    for g in groups
])

for g, y in zip(groups, gold):

    assert (
        str(records[int(g)]["item_id"])
        == str(pids[int(y)])
    )

tune = ns["tune"]
hold = ns["hold"]

for data in [tune, hold]:

    assert not np.intersect1d(
        groups,
        data["global_indices"]
    ).size

    assert not np.intersect1d(
        gold,
        data["gold"]
    ).size

P = F.normalize(
    torch.as_tensor(
        pcache["vectors"],
        dtype=torch.float32,
        device=device
    ),
    dim=-1
)

N = len(groups)
M = len(pids)

assert M == 50000

print("\n===== V190 DATA STATUS =====")

print(json.dumps({
    "training_queries": N,
    "products": M,
    "embedding_dimension": P.shape[-1],
    "legacy_shape": list(legacy.shape),
    "negatives_per_query": NEGATIVES,
    "gpu": torch.cuda.get_device_name(0),
    "new_bert_inference": False,
    "new_training": False
}, indent=2))

@torch.inference_mode()
def dense_retrieval(rows):

    all_ids = []
    all_scores = []

    for start in range(
        0, len(rows), DENSE_BATCH
    ):

        ix = rows[
            start:start+DENSE_BATCH
        ]

        qrows = query_rows[ix]

        q = F.normalize(
            torch.as_tensor(
                qcache["vectors"][qrows],
                dtype=torch.float32,
                device=device
            ),
            dim=-1
        )

        available = torch.as_tensor(
            qcache["available"][qrows],
            dtype=torch.bool,
            device=device
        )

        assert available.any(
            dim=1
        ).all().item()

        sim = torch.matmul(
            q,
            P.T
        )

        mask = available[
            :, :, None
        ]

        count = mask.sum(
            dim=1
        ).clamp_min(1)

        mean = (
            sim.masked_fill(
                ~mask, 0
            ).sum(dim=1)
            / count
        )

        maximum = sim.masked_fill(
            ~mask, -1e4
        ).max(dim=1).values

        score = (
            0.5 * mean
            + 0.5 * maximum
        )

        ss, rr = torch.topk(
            score,
            k=TOP,
            dim=1
        )

        all_ids.append(
            rr.cpu().numpy()
        )

        all_scores.append(
            ss.cpu().numpy()
        )

    return (
        np.concatenate(
            all_ids
        ).astype(np.int32),
        np.concatenate(
            all_scores
        ).astype(np.float32)
    )

def sparse_retrieval(rows):

    tfidf_ids = []
    tfidf_scores = []

    bm25_ids = []
    bm25_scores = []

    for i in rows:

        query = ns[
            "query_representation"
        ](
            int(groups[i])
        )

        a, av = ns["search"](
            query,
            tfidf_config
        )

        b, bv = ns["search"](
            query,
            bm25_config
        )

        tfidf_ids.append(a)
        tfidf_scores.append(av)

        bm25_ids.append(b)
        bm25_scores.append(bv)

    return {
        "tfidf_ids": np.asarray(
            tfidf_ids,
            dtype=np.int32
        ),
        "tfidf_scores": np.asarray(
            tfidf_scores,
            dtype=np.float32
        ),
        "bm25_ids": np.asarray(
            bm25_ids,
            dtype=np.int32
        ),
        "bm25_scores": np.asarray(
            bm25_scores,
            dtype=np.float32
        )
    }

def select_negatives(
    row,
    source_lists
):

    y = int(gold[row])

    selected = []
    origins = []
    source_ranks = []

    def add(
        candidates,
        limit,
        source_id
    ):

        added = 0

        if limit <= 0:
            return

        for rank, pid in enumerate(
            candidates, 1
        ):

            pid = int(pid)

            if (
                pid < 0
                or pid >= M
                or pid == y
                or pid in selected
            ):
                continue

            selected.append(pid)
            origins.append(source_id)
            source_ranks.append(rank)

            added += 1

            if (
                added >= limit
                or len(selected) >= NEGATIVES
            ):
                break

    for source_id, candidates in enumerate(
        source_lists
    ):

        add(
            candidates[:20],
            4,
            source_id
        )

    if len(selected) < NEGATIVES:

        for source_id, candidates in enumerate(
            source_lists
        ):

            add(
                candidates,
                NEGATIVES - len(selected),
                source_id
            )

            if len(selected) == NEGATIVES:
                break

    assert len(selected) == NEGATIVES

    assert len(
        set(selected)
    ) == NEGATIVES

    assert y not in selected

    return (
        np.asarray(
            selected,
            dtype=np.int32
        ),
        np.asarray(
            origins,
            dtype=np.int8
        ),
        np.asarray(
            source_ranks,
            dtype=np.int16
        )
    )

parts = []

torch.cuda.reset_peak_memory_stats()

print("\n===== V190 MULTISOURCE MINING =====")

for start in range(
    0, N, CHUNK
):

    end = min(
        start + CHUNK,
        N
    )

    rows = np.arange(
        start,
        end
    )

    path = OUT / (
        f"part_{start:06d}.npz"
    )

    if path.exists():

        data = load(path)

        assert np.array_equal(
            data["global_indices"],
            groups[rows]
        )

        assert np.array_equal(
            data["gold"],
            gold[rows]
        )

        assert data[
            "negative_ids"
        ].shape == (
            len(rows),
            NEGATIVES
        )

        parts.append(path)

        print(json.dumps({
            "stage": "cached",
            "completed": end,
            "total": N
        }), flush=True)

        continue

    sparse = sparse_retrieval(
        rows
    )

    dense_ids, dense_scores = (
        dense_retrieval(rows)
    )

    negatives = []
    origins = []
    ranks = []

    for local, row in enumerate(
        rows
    ):

        candidates = [
            sparse["tfidf_ids"][local],
            sparse["bm25_ids"][local],
            dense_ids[local],
            legacy[row]
        ]

        neg, src, rank = (
            select_negatives(
                int(row),
                candidates
            )
        )

        negatives.append(neg)
        origins.append(src)
        ranks.append(rank)

    atomic_save(
        path,
        rows=rows,
        global_indices=groups[rows],
        gold=gold[rows],
        negative_ids=np.asarray(
            negatives
        ),
        negative_sources=np.asarray(
            origins
        ),
        negative_source_ranks=np.asarray(
            ranks
        ),
        dense_ids=dense_ids,
        dense_scores=dense_scores,
        **sparse
    )

    parts.append(path)

    print(json.dumps({
        "stage": "mining",
        "completed": end,
        "total": N,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        ),
        "peak_vram_gb": round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3
        )
    }), flush=True)

print("\n===== V190 FINAL VALIDATION =====")

chunks = [
    load(path)
    for path in parts
]

keys = [
    "rows",
    "global_indices",
    "gold",
    "negative_ids",
    "negative_sources",
    "negative_source_ranks",
    "tfidf_ids",
    "tfidf_scores",
    "bm25_ids",
    "bm25_scores",
    "dense_ids",
    "dense_scores"
]

final = {
    key: np.concatenate([
        chunk[key]
        for chunk in chunks
    ], axis=0)
    for key in keys
}

assert np.array_equal(
    final["rows"],
    np.arange(N)
)

assert np.array_equal(
    final["global_indices"],
    groups
)

assert np.array_equal(
    final["gold"],
    gold
)

negative_ids = final[
    "negative_ids"
]

assert negative_ids.shape == (
    N,
    NEGATIVES
)

assert (
    (negative_ids >= 0)
    & (negative_ids < M)
).all()

assert not (
    negative_ids
    == gold[:, None]
).any()

assert (
    np.diff(
        np.sort(
            negative_ids,
            axis=1
        ),
        axis=1
    ) > 0
).all()

source_count = Counter(
    SOURCE_NAMES[int(i)]
    for i in final[
        "negative_sources"
    ].reshape(-1)
)

def retrieval_metrics(ids):

    hit = ids == gold[:, None]

    ranks = np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

    return {
        f"R@{k}": float(
            (ranks <= k).mean()
        )
        for k in [
            1, 5, 10, 20,
            50, 100
        ]
    }

overlap = np.asarray([
    len(
        set(negative_ids[i])
        & set(old_candidates[i])
    )
    for i in range(N)
])

report = {
    "training_queries": N,
    "negatives_per_query": NEGATIVES,
    "total_negatives": N * NEGATIVES,
    "negative_sources": dict(
        source_count
    ),
    "mean_overlap_with_v172_candidates":
        float(overlap.mean()),
    "mean_new_negatives":
        float(
            (NEGATIVES - overlap).mean()
        ),
    "tfidf_train_recall":
        retrieval_metrics(
            final["tfidf_ids"]
        ),
    "bm25_train_recall":
        retrieval_metrics(
            final["bm25_ids"]
        ),
    "dense_train_recall":
        retrieval_metrics(
            final["dense_ids"]
        ),
    "duplicate_negatives": False,
    "gold_in_negatives": False,
    "tune_holdout_used_for_training": False,
    "new_bert_inference": False,
    "new_model_training": False,
    "elapsed_seconds": round(
        time.perf_counter() - START,
        2
    ),
    "peak_vram_gb": round(
        torch.cuda.max_memory_allocated()
        / 1024**3,
        3
    )
}

atomic_save(
    OUT / "training_groups.npz",
    source_names=np.asarray(
        SOURCE_NAMES
    ),
    **final
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2
    )

print("\n===== V190 FINAL STATUS =====")

print(json.dumps(
    report,
    indent=2
))

print("\nSaved:", OUT)
print("No new BERT inference.")
print("No model training.")
print("No test inference.")
print("No Kaggle submission.")
