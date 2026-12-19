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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "dynamic_negatives_v193"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
CHUNK = 256
TOP = 100

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def atomic_save(path, **payload):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)

V192 = O / "contrastive_encoder_v192"
V190 = O / "multisource_negatives_v190"

required = [
    ROOT / "train_contrastive_encoder_v192.py",
    V192 / "summary.json",
    V192 / "best.pt",
    V192 / "best_product_index.npy",
    V190 / "training_groups.npz"
]

for path in required:
    assert path.exists(), f"Missing: {path}"

report = json.loads(
    (V192 / "summary.json").read_text(
        encoding="utf-8-sig"
    )
)["summary"]

assert report["best_epoch"] > 0, (
    "V192 did not adopt an improved checkpoint"
)

assert (
    report["best_tune"]["R@10"]
    > report["initial_tune"]["R@10"]
)

assert (
    report["final_holdout"]["R@10"]
    >= report["initial_holdout"]["R@10"]
), "V192 holdout R10 decreased; review before continuing"

assert (
    report["final_holdout"]["R@100"]
    >= report["initial_holdout"]["R@100"] - 0.01
), "V192 holdout R100 decreased too much"

print("===== V193 CHECKPOINT STATUS =====")

print(json.dumps({
    "best_epoch": report["best_epoch"],
    "tune_R10": report["best_tune"]["R@10"],
    "holdout_R10": report["final_holdout"]["R@10"],
    "holdout_R100": report["final_holdout"]["R@100"]
}, indent=2))

source = ROOT / "train_contrastive_encoder_v192.py"

code = source.read_text(
    encoding="utf-8-sig"
)

marker = "train_rows = rng.permutation("

assert code.count(marker) == 1

prefix = code.split(marker, 1)[0]

ns = {
    "__file__": str(source),
    "__name__": "__v193_reuse__"
}

exec(
    compile(prefix, str(source), "exec"),
    ns
)

ns["TOP"] = TOP

assert ns["load_checkpoint"]() == report["best_epoch"]

ns["qmodel"].eval()
ns["pmodel"].eval()

if "teacher_q" in ns:
    del ns["teacher_q"]

if "teacher_p" in ns:
    del ns["teacher_p"]

if "optimizer" in ns:
    del ns["optimizer"]

torch.cuda.empty_cache()

product_index = np.load(
    V192 / "best_product_index.npy",
    allow_pickle=False
)

mined = load(
    V190 / "training_groups.npz"
)

groups = mined["global_indices"].reshape(-1)
gold = mined["gold"].reshape(-1)

old_negatives = mined["negative_ids"]
old_sources = mined["negative_sources"]

N = len(groups)
M = len(ns["pids"])

assert N == 18000
assert M == 50000
assert product_index.shape[0] == M
assert np.isfinite(product_index).all()

assert old_negatives.shape == (N, 16)

assert np.array_equal(
    groups,
    ns["groups"].reshape(-1)
)

assert np.array_equal(
    gold,
    ns["gold"].reshape(-1)
)

for split in ["tune", "hold"]:
    assert not np.intersect1d(
        groups,
        ns[split]["global_indices"]
    ).size

    assert not np.intersect1d(
        gold,
        ns[split]["gold"]
    ).size

print("\n===== V193 DATA STATUS =====")

print(json.dumps({
    "queries": N,
    "products": M,
    "product_index_shape": list(product_index.shape),
    "gpu": torch.cuda.get_device_name(0),
    "new_product_encoding": False,
    "new_query_encoding": True,
    "new_training": False
}, indent=2))

P = torch.nn.functional.normalize(
    torch.as_tensor(
        product_index,
        dtype=torch.float32,
        device="cuda"
    ),
    dim=-1
)

@torch.inference_mode()
def retrieve_rows(rows):

    all_ids = []
    all_scores = []

    for start in range(0, len(rows), 32):

        current = rows[start:start + 32]

        q, available = ns["encode_queries"](
            groups[current]
        )

        scores = ns["pooled_similarity"](
            q,
            P,
            available
        )

        values, indices = torch.topk(
            scores,
            k=TOP,
            dim=1
        )

        all_ids.append(
            indices.cpu().numpy().astype(np.int32)
        )

        all_scores.append(
            values.cpu().numpy().astype(np.float32)
        )

    return (
        np.concatenate(all_ids),
        np.concatenate(all_scores)
    )

def select_negatives(row, dynamic_ids):

    y = int(gold[row])

    selected = []
    sources = []

    def add(values, limit, source):

        added = 0

        if limit <= 0:
            return

        for pid in values:

            pid = int(pid)

            if (
                pid == y
                or pid < 0
                or pid >= M
                or pid in selected
            ):
                continue

            selected.append(pid)
            sources.append(source)
            added += 1

            if added >= limit or len(selected) == 16:
                break

    add(
        dynamic_ids[:30],
        6,
        2
    )

    add(
        old_negatives[row][old_sources[row] == 0],
        4,
        0
    )

    add(
        old_negatives[row][old_sources[row] == 1],
        4,
        1
    )

    add(
        old_negatives[row][old_sources[row] == 3],
        2,
        3
    )

    add(
        dynamic_ids,
        16 - len(selected),
        2
    )

    assert len(selected) == 16
    assert len(set(selected)) == 16
    assert y not in selected

    return (
        np.asarray(selected, dtype=np.int32),
        np.asarray(sources, dtype=np.int8)
    )

manifest = {
    "best_epoch": report["best_epoch"],
    "queries": N,
    "products": M,
    "top": TOP,
    "checkpoint_mtime": (
        V192 / "best.pt"
    ).stat().st_mtime_ns,
    "index_mtime": (
        V192 / "best_product_index.npy"
    ).stat().st_mtime_ns,
    "mined_mtime": (
        V190 / "training_groups.npz"
    ).stat().st_mtime_ns
}

manifest_path = OUT / "manifest.json"

if manifest_path.exists():

    previous = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    assert previous == manifest, (
        "Checkpoint or configuration changed"
    )

else:

    assert not list(OUT.glob("part_*.npz"))

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

parts = []

torch.cuda.reset_peak_memory_stats()

print("\n===== V193 DYNAMIC MINING =====")

for start in range(0, N, CHUNK):

    end = min(start + CHUNK, N)

    rows = np.arange(start, end)

    path = OUT / f"part_{start:06d}.npz"

    if path.exists():

        cached = load(path)

        assert np.array_equal(
            cached["global_indices"],
            groups[rows]
        )

        assert np.array_equal(
            cached["gold"],
            gold[rows]
        )

        parts.append(path)

        print(json.dumps({
            "stage": "cached",
            "completed": end,
            "total": N
        }), flush=True)

        continue

    dense_ids, dense_scores = retrieve_rows(rows)

    negatives = []
    sources = []

    for j, row in enumerate(rows):

        neg, src = select_negatives(
            int(row),
            dense_ids[j]
        )

        negatives.append(neg)
        sources.append(src)

    atomic_save(
        path,
        rows=rows,
        global_indices=groups[rows],
        gold=gold[rows],
        negative_ids=np.asarray(negatives),
        negative_sources=np.asarray(sources),
        dense_ids=dense_ids,
        dense_scores=dense_scores
    )

    parts.append(path)

    print(json.dumps({
        "stage": "dynamic_mining",
        "completed": end,
        "total": N,
        "elapsed_seconds": round(
            time.perf_counter() - START, 2
        )
    }), flush=True)

chunks = [load(path) for path in parts]

final = {
    key: np.concatenate(
        [chunk[key] for chunk in chunks],
        axis=0
    )
    for key in chunks[0]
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

negatives = final["negative_ids"]

assert negatives.shape == (N, 16)

assert not (
    negatives == gold[:, None]
).any()

assert (
    np.diff(
        np.sort(negatives, axis=1),
        axis=1
    ) > 0
).all()

def metrics(ids):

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
        for k in [1, 5, 10, 20, 50, 100]
    }

new_counts = np.asarray([
    len(
        set(negatives[i])
        - set(old_negatives[i])
    )
    for i in range(N)
])

source_names = [
    "tfidf",
    "bm25",
    "dynamic_dense",
    "legacy"
]

source_counts = {
    name: int(
        (final["negative_sources"] == i).sum()
    )
    for i, name in enumerate(source_names)
}

old_dense = metrics(
    mined["dense_ids"]
)

new_dense = metrics(
    final["dense_ids"]
)

atomic_save(
    OUT / "training_groups.npz",
    source_names=np.asarray(source_names),
    tfidf_ids=mined["tfidf_ids"],
    tfidf_scores=mined["tfidf_scores"],
    bm25_ids=mined["bm25_ids"],
    bm25_scores=mined["bm25_scores"],
    **final
)

summary = {
    "queries": N,
    "negative_pairs": N * 16,
    "checkpoint_epoch": report["best_epoch"],
    "negative_sources": source_counts,
    "old_dense_train_recall": old_dense,
    "new_dense_train_recall": new_dense,
    "mean_new_negatives": float(new_counts.mean()),
    "total_new_negatives": int(new_counts.sum()),
    "new_negative_fraction": float(
        new_counts.sum() / (N * 16)
    ),
    "gold_in_negatives": False,
    "duplicate_negatives": False,
    "new_product_encoding": False,
    "new_query_encoding": True,
    "new_model_training": False,
    "peak_vram_gb": round(
        torch.cuda.max_memory_allocated()
        / 1024**3, 3
    ),
    "elapsed_seconds": round(
        time.perf_counter() - START, 2
    )
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n===== V193 FINAL STATUS =====")

print(json.dumps(summary, indent=2))

print("\nSaved:", OUT)
print("V192 checkpoint unchanged.")
print("No new model training.")
print("No test inference.")
print("No Kaggle submission.")