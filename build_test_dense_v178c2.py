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
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deploy_v121_v129 import (
    atomic_npz,
    atomic_json,
    run_lock,
    sha
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "test_dense_v178c2"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

ENCODE_CHUNK = 256
SCORE_BATCH = 64

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

assert torch.cuda.is_available()

device = torch.device("cuda")

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

SOURCE = ROOT / "evaluate_multiview_dense_v163.py"

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

marker = 'cache_path = OUT / "product_embeddings.npz"'

require(
    marker in source,
    "V163 source marker not found"
)

namespace = {
    "__file__": str(SOURCE),
    "__name__": "__v178c2__"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(SOURCE),
        "exec"
    ),
    namespace
)

text = namespace["text"]
encode = namespace["encode"]
get_model = namespace["get_model"]

META_PATH = (
    O / "test_features_v178b/test_metadata.npz"
)

PRODUCT_PATH = (
    O / "large_scale_dense_v173"
    / "full_product_embeddings.npz"
)

QUERY_PATH = (
    O / "large_scale_dense_v173"
    / "all_query_embeddings.npz"
)

RESULT_PATH = (
    O / "large_scale_dense_v173/results.npz"
)

meta = load(META_PATH)
products = load(PRODUCT_PATH)
dev_queries = load(QUERY_PATH)
v173 = load(RESULT_PATH)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

test = read(
    ROOT / "data/test_queries.json"
)

pids = read(
    O / "product_ids.json"
)

query_ids = np.asarray([
    str(row["query_id"])
    for row in test
])

ids = meta["ids"]

N, K = ids.shape

require(N == 19858, "Unexpected test count")
require(K == 100, "Unexpected candidate count")
require(meta["mask"].all(), "Invalid mask")

require(
    np.array_equal(
        query_ids,
        meta["query_ids"].astype(str)
    ),
    "Test query mapping mismatch"
)

require(
    np.array_equal(
        products["product_ids"],
        np.arange(len(pids))
    ),
    "Product embedding mapping mismatch"
)

require(
    np.array_equal(
        hold["ids"],
        v173["ids"]
    ),
    "Holdout candidate mismatch"
)

require(
    np.array_equal(
        hold["gold"].reshape(-1),
        v173["gold"].reshape(-1)
    ),
    "Holdout gold mismatch"
)

require(
    np.array_equal(
        hold["global_indices"].reshape(-1),
        v173["global_indices"].reshape(-1)
    ),
    "Holdout query mismatch"
)

HIDDEN = products["vectors"].shape[-1]

require(
    HIDDEN == 384,
    "Unexpected embedding dimension"
)

require(
    products["vectors"].shape
    == (50000, HIDDEN),
    "Product embedding shape mismatch"
)

require(
    np.isfinite(products["vectors"]).all(),
    "Nonfinite product embeddings"
)

require(
    ((ids >= 0) & (ids < len(pids))).all(),
    "Invalid test candidate IDs"
)

require(
    (
        np.diff(
            np.sort(ids, axis=1),
            axis=1
        ) > 0
    ).all(),
    "Duplicate candidates"
)

MODES = [
    "initial",
    "train_3000",
    "train_18000"
]

CHECKPOINTS = {
    mode: (
        O / "large_scale_dense_v173"
        / f"{mode}_best.pt"
    )
    for mode in MODES
    if mode != "initial"
}

print("\n===== V178C2 DATA STATUS =====")

print(json.dumps({
    "test_queries": N,
    "candidate_pairs": N * K,
    "cached_products": len(
        products["product_ids"]
    ),
    "hidden": HIDDEN,
    "maximum_review_embeddings": N * 5,
    "gpu": torch.cuda.get_device_name(0),
    "new_training": False
}, indent=2))

class ResidualProjection(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.down = nn.Linear(
            hidden, 128
        )

        self.up = nn.Linear(
            128, hidden
        )

    def forward(self, x):

        delta = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + delta,
            dim=-1
        )

class DenseRanker(nn.Module):

    def __init__(self):

        super().__init__()

        self.query = ResidualProjection(
            HIDDEN
        )

        self.product = ResidualProjection(
            HIDDEN
        )

    def forward(self, q, p, mask):

        q_new = self.query(q)
        p_new = self.product(p)

        return aggregate(
            q_new,
            p_new,
            mask
        )

def aggregate(q, p, mask):

    values = torch.einsum(
        "brh,bch->bcr",
        q, p
    )

    mask = mask[:, None, :]

    mean = (
        values.masked_fill(
            ~mask, 0.0
        ).sum(dim=-1)
        / mask.sum(dim=-1).clamp_min(1)
    )

    maximum = values.masked_fill(
        ~mask, -1e4
    ).max(dim=-1).values

    return (
        0.5 * mean
        + 0.5 * maximum
    )

models = {}

for mode in MODES:

    if mode == "initial":

        models[mode] = None
        continue

    checkpoint = torch.load(
        CHECKPOINTS[mode],
        map_location="cpu",
        weights_only=True
    )

    require(
        checkpoint["hidden"] == HIDDEN,
        f"{mode}: checkpoint dimension mismatch"
    )

    model = DenseRanker().to(device)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    model.eval()

    models[mode] = model

P = F.normalize(
    torch.as_tensor(
        products["vectors"],
        dtype=torch.float32,
        device=device
    ),
    dim=-1
)

@torch.inference_mode()
def predict(
    mode,
    vectors,
    available,
    candidates
):

    output = []

    for start in range(
        0,
        len(candidates),
        SCORE_BATCH
    ):

        end = min(
            start + SCORE_BATCH,
            len(candidates)
        )

        q = F.normalize(
            torch.as_tensor(
                vectors[start:end],
                dtype=torch.float32,
                device=device
            ),
            dim=-1
        )

        mask = torch.as_tensor(
            available[start:end],
            dtype=torch.bool,
            device=device
        )

        cc = torch.as_tensor(
            candidates[start:end],
            dtype=torch.long,
            device=device
        )

        p = P[cc]

        if mode == "initial":

            scores = aggregate(
                q, p, mask
            )

        else:

            scores = models[mode](
                q, p, mask
            )

        output.append(
            scores.cpu().numpy()
        )

    result = np.concatenate(
        output,
        axis=0
    ).astype(np.float32)

    require(
        np.isfinite(result).all(),
        f"{mode}: nonfinite scores"
    )

    return result

print("\n===== V178C2 HOLDOUT REPLAY =====")

dev_lookup = {
    int(g): i
    for i, g in enumerate(
        dev_queries["groups"]
    )
}

probe = np.unique(
    np.linspace(
        0,
        len(hold["ids"]) - 1,
        64,
        dtype=int
    )
)

dev_rows = np.asarray([
    dev_lookup[
        int(hold["global_indices"][i])
    ]
    for i in probe
])

for mode in MODES:

    actual = predict(
        mode,
        dev_queries["vectors"][dev_rows],
        dev_queries["available"][dev_rows],
        hold["ids"][probe]
    )

    expected = v173[
        f"{mode}_holdout_scores"
    ][probe]

    error = np.abs(
        actual - expected
    )

    print(json.dumps({
        "model": mode,
        "pairs": int(error.size),
        "mae": float(error.mean()),
        "max_error": float(error.max())
    }))

    require(
        error.max() < 1e-4,
        f"{mode}: score replay failed"
    )

def reviews(row):

    values = [
        text(r.get("text", ""))
        for r in row["reviews"]
        if isinstance(r, dict)
    ]

    return [
        v for v in values
        if v
    ][:5] or [""]

print("\n===== V178C2 ENCODER REPLAY =====")

encoder = get_model(
    "query_encoder"
)

train = read(
    ROOT / "data/train_gold.json"
)

probe_groups = hold[
    "global_indices"
][probe[:16]]

encoding_errors = []

for g in probe_groups:

    g = int(g)

    j = dev_lookup[g]

    rr = reviews(train[g])

    encoded = encode(
        encoder,
        rr
    ).astype(np.float16)

    expected = dev_queries["vectors"][
        j,
        dev_queries["available"][j]
    ]

    require(
        encoded.shape == expected.shape,
        "Review embedding shape mismatch"
    )

    error = np.abs(
        encoded.astype(np.float32)
        - expected.astype(np.float32)
    )

    encoding_errors.extend(
        error.ravel().tolist()
    )

encoding_errors = np.asarray(
    encoding_errors
)

print(json.dumps({
    "queries": len(probe_groups),
    "mae": float(
        encoding_errors.mean()
    ),
    "max_error": float(
        encoding_errors.max()
    )
}))

require(
    encoding_errors.mean() < 5e-4
    and encoding_errors.max() < 1e-2,
    "Query encoder replay failed"
)

del train
del hold
del dev_queries
del v173

hash_paths = [
    Path(__file__).resolve(),
    SOURCE,
    META_PATH,
    PRODUCT_PATH,
    QUERY_PATH,
    RESULT_PATH,
    ROOT / "data/test_queries.json",
    O / "product_ids.json",
    *CHECKPOINTS.values()
]

encoder_dir = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
    / "query_encoder"
)

require(
    encoder_dir.is_dir(),
    "Query encoder directory missing"
)

hash_paths.extend([
    path for path in encoder_dir.iterdir()
    if path.is_file()
])

manifest = {
    "queries": N,
    "candidate_width": K,
    "hidden": HIDDEN,
    "modes": MODES,
    "inputs": {
        str(path.relative_to(ROOT)): sha(path)
        for path in sorted(set(hash_paths))
    }
}

manifest_path = OUT / "manifest.json"

query_cache_path = (
    OUT / "query_embeddings.npz"
)

progress_path = (
    OUT / "query_progress.npz"
)

with run_lock(OUT):

    if manifest_path.exists():

        require(
            read(manifest_path) == manifest,
            "Input manifest changed"
        )

    else:

        require(
            not query_cache_path.exists()
            and not progress_path.exists(),
            "Existing cache without manifest"
        )

        atomic_json(
            manifest_path,
            manifest
        )

    vectors = np.zeros(
        (N, 5, HIDDEN),
        dtype=np.float16
    )

    available = np.zeros(
        (N, 5),
        dtype=bool
    )

    done = np.zeros(
        N,
        dtype=bool
    )

    def restore_embeddings(path):

        cache = load(path)

        require(
            np.array_equal(
                cache["query_ids"],
                query_ids
            ),
            "Embedding query mismatch"
        )

        require(
            cache["vectors"].shape
            == (N, 5, HIDDEN),
            "Embedding shape mismatch"
        )

        require(
            cache["vectors"].dtype
            == np.float16,
            "Embedding dtype mismatch"
        )

        require(
            cache["available"].shape
            == (N, 5),
            "Availability shape mismatch"
        )

        return cache

    if query_cache_path.exists():

        cache = restore_embeddings(
            query_cache_path
        )

        vectors = cache["vectors"]
        available = cache["available"]

        done[:] = True

        print("Loaded complete query cache.")

    elif progress_path.exists():

        cache = restore_embeddings(
            progress_path
        )

        vectors = cache["vectors"]
        available = cache["available"]
        done = cache["done"]

        require(
            done.shape == (N,)
            and done.dtype == np.bool_,
            "Invalid completion flags"
        )

        print("Resumed:", int(done.sum()))

    require(
        available.dtype == np.bool_,
        "Invalid availability dtype"
    )

    require(
        available[done].any(axis=1).all(),
        "Completed query without embeddings"
    )

    require(
        np.isfinite(vectors[done]).all(),
        "Invalid cached embeddings"
    )

    pending = np.flatnonzero(
        ~done
    )

    print("\n===== V178C2 QUERY ENCODING =====")

    print("Missing queries:", len(pending))

    torch.cuda.reset_peak_memory_stats()

    for start in range(
        0,
        len(pending),
        ENCODE_CHUNK
    ):

        rows = pending[
            start:start+ENCODE_CHUNK
        ]

        rr = [
            reviews(test[int(i)])
            for i in rows
        ]

        flat = [
            review
            for group in rr
            for review in group
        ]

        embedded = encode(
            encoder,
            flat
        ).astype(np.float16)

        require(
            embedded.shape
            == (len(flat), HIDDEN),
            "Encoded review shape mismatch"
        )

        require(
            np.isfinite(embedded).all(),
            "Nonfinite review embeddings"
        )

        offset = 0

        for i, group in zip(rows, rr):

            n = len(group)

            vectors[i] = 0
            available[i] = False

            vectors[i, :n] = (
                embedded[offset:offset+n]
            )

            available[i, :n] = True

            done[i] = True

            offset += n

        require(
            offset == len(flat),
            "Review offset mismatch"
        )

        completed = min(
            start + ENCODE_CHUNK,
            len(pending)
        )

        if (
            completed % 2048 == 0
            or completed == len(pending)
        ):

            atomic_npz(
                progress_path,
                query_ids=query_ids,
                vectors=vectors,
                available=available,
                done=done
            )

            print(json.dumps({
                "completed": int(done.sum()),
                "total": N,
                "encoded_reviews": int(
                    available.sum()
                ),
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

    require(
        done.all(),
        "Incomplete query embeddings"
    )

    require(
        available.any(axis=1).all(),
        "Missing review embeddings"
    )

    require(
        np.isfinite(vectors).all(),
        "Nonfinite final embeddings"
    )

    if not query_cache_path.exists():

        atomic_npz(
            query_cache_path,
            query_ids=query_ids,
            vectors=vectors,
            available=available
        )

    del encoder

    torch.cuda.empty_cache()

    print("\n===== V178C2 TEST SCORING =====")

    score_bank = {}

    for mode in MODES:

        path = OUT / f"{mode}_scores.npz"

        if path.exists():

            cache = load(path)

            require(
                np.array_equal(
                    cache["query_ids"],
                    query_ids
                ),
                "Cached score query mismatch"
            )

            require(
                np.array_equal(
                    cache["ids"],
                    ids
                ),
                "Cached score candidate mismatch"
            )

            scores = cache["scores"]

            print("Loaded scores:", mode)

        else:

            scores = predict(
                mode,
                vectors,
                available,
                ids
            )

            atomic_npz(
                path,
                query_ids=query_ids,
                ids=ids,
                scores=scores
            )

        require(
            scores.shape == (N, K),
            "Test score shape mismatch"
        )

        require(
            np.isfinite(scores).all(),
            "Invalid test scores"
        )

        score_bank[mode] = scores

        print(json.dumps({
            "model": mode,
            "shape": list(scores.shape),
            "finite_fraction": float(
                np.isfinite(scores).mean()
            ),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "elapsed_seconds": round(
                time.perf_counter() - START,
                2
            )
        }), flush=True)

    atomic_npz(
        OUT / "test_scores.npz",
        query_ids=query_ids,
        ids=ids,
        mask=meta["mask"],
        initial_scores=score_bank[
            "initial"
        ],
        train_3000_scores=score_bank[
            "train_3000"
        ],
        train_18000_scores=score_bank[
            "train_18000"
        ]
    )

    correlations = {}

    for mode in MODES[1:]:

        corr = np.corrcoef(
            score_bank["initial"].ravel(),
            score_bank[mode].ravel()
        )[0, 1]

        correlations[mode] = float(corr)

    report = {
        "queries": N,
        "candidate_pairs": N * K,
        "completed_queries": int(done.sum()),
        "review_embeddings": int(
            available.sum()
        ),
        "query_embedding_shape": list(
            vectors.shape
        ),
        "cached_products": len(P),
        "models": MODES,
        "holdout_replay_passed": True,
        "encoder_replay_passed": True,
        "initial_model_correlations":
            correlations,
        "gpu_used": True,
        "new_training": False,
        "new_product_encoding": False,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        )
    }

    atomic_json(
        OUT / "summary.json",
        report
    )

    if progress_path.exists():

        progress_path.unlink()

    print("\n===== V178C2 FINAL STATUS =====")

    print(json.dumps(
        report,
        indent=2
    ))

print("\nSaved:", OUT)
print("Original checkpoints not modified.")
print("New model training: No")
print("No submission generated.")
