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
import re
import html
import numpy as np
import torch
import torch.nn.functional as F
import lightgbm as lgb

from transformers import AutoTokenizer, AutoModel

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "multiview_dense_v163"
OUT.mkdir(parents=True, exist_ok=True)

TOP = 50
BATCH = 32
MAX_LENGTH = 128
START = time.perf_counter()

MODEL = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def text(x):
    if isinstance(x, list):
        return " ".join(map(text, x))

    return re.sub(
        r"\s+", " ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

def clean(x):
    return np.nan_to_num(
        x.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

def zscore(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

train = read(ROOT / "data/train_gold.json")
pids = read(O / "product_ids.json")

catalog = {
    p["item_id"]: p
    for p in read(ROOT / "data/catalog.json")
}

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

for d in [tune, hold]:

    assert d["mask"].all()

    for q, y in zip(
        d["global_indices"],
        d["gold"]
    ):

        assert (
            train[int(q)]["item_id"]
            == pids[int(y)]
        )

def prepare(d, score_key):

    scores = clean(d[score_key])

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    top_idx = order[:, :TOP]

    all_ids = np.take_along_axis(
        d["ids"],
        order,
        axis=1
    )

    candidates = all_ids[:, :TOP]

    return {
        "candidates": candidates,
        "all_ids": all_ids,
        "gold": d["gold"].reshape(-1),
        "groups": d["global_indices"],
        "raw": np.take_along_axis(
            clean(d["features"]),
            top_idx[:, :, None],
            axis=1
        ),
        "base_scores": np.take_along_axis(
            scores,
            top_idx,
            axis=1
        )
    }

tr = prepare(tune, "combined_oof")
va = prepare(hold, "combined_scores")

unique_products = np.unique(
    np.concatenate([
        tr["candidates"].reshape(-1),
        va["candidates"].reshape(-1)
    ])
)

fields = [
    "full",
    "title_store",
    "features",
    "description"
]

print("===== V163 DATA STATUS =====")
print("Tune:", tr["candidates"].shape)
print("Holdout:", va["candidates"].shape)
print("Unique products:", len(unique_products))
print("Product encoding upper bound:", len(unique_products) * 4)

assert torch.cuda.is_available()

device = torch.device("cuda")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL / "query_encoder"),
    local_files_only=True
)

def get_model(name):

    return AutoModel.from_pretrained(
        str(MODEL / name),
        local_files_only=True
    ).to(device).eval()

@torch.inference_mode()
def encode(model, texts):

    outputs = []

    for start in range(
        0, len(texts), BATCH
    ):

        batch = tokenizer(
            texts[start:start+BATCH],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
            return_special_tokens_mask=True
        )

        special = batch.pop(
            "special_tokens_mask"
        ).to(device)

        batch = {
            k: v.to(device)
            for k, v in batch.items()
        }

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_bf16_supported()
        ):

            h = model(
                **batch
            ).last_hidden_state.float()

        valid = (
            batch["attention_mask"].bool()
            & ~special.bool()
        )

        mean = (
            (h * valid.unsqueeze(-1)).sum(dim=1)
            / valid.sum(dim=1, keepdim=True).clamp_min(1)
        )

        mean = F.normalize(
            mean,
            dim=-1
        )

        outputs.append(
            mean.cpu().numpy()
        )

    return np.concatenate(
        outputs,
        axis=0
    ).astype(np.float32)

def product_views(pid):

    p = catalog[pids[int(pid)]]

    title = text(p.get("title"))
    store = text(p.get("store"))
    features = text(p.get("features"))
    description = text(p.get("description"))

    return [
        " ".join([
            title, store,
            features, description
        ]).strip(),
        " ".join([
            title, store
        ]).strip(),
        features,
        description
    ]

cache_path = OUT / "product_embeddings.npz"

if cache_path.exists():

    cache = load(cache_path)

    assert np.array_equal(
        cache["product_ids"],
        unique_products
    )

    assert np.array_equal(
        cache["fields"],
        np.asarray(fields)
    )

    assert int(cache["max_length"].item()) == MAX_LENGTH

    product_embeddings = cache["embeddings"]
    product_available = cache["available"]

    print("Loaded product embedding cache.")

else:

    model = get_model("product_encoder")

    views = [
        product_views(pid)
        for pid in unique_products
    ]

    product_available = np.asarray([
        [bool(v) for v in row]
        for row in views
    ])

    hidden = model.config.hidden_size

    product_embeddings = np.zeros(
        (len(unique_products), 4, hidden),
        dtype=np.float16
    )

    torch.cuda.reset_peak_memory_stats()

    for j, field in enumerate(fields):

        active = np.flatnonzero(
            product_available[:, j]
        )

        field_path = OUT / f"product_{field}.npz"

        if field_path.exists():

            cache = load(field_path)

            assert np.array_equal(
                cache["product_ids"],
                unique_products
            )

            assert int(
                cache["max_length"].item()
            ) == MAX_LENGTH

            product_embeddings[:, j] = (
                cache["embeddings"]
            )

            print("Loaded field:", field)

            continue

        for start in range(
            0, len(active), 512
        ):

            ix = active[start:start+512]

            values = [
                views[int(i)][j]
                for i in ix
            ]

            product_embeddings[ix, j] = (
                encode(model, values)
                .astype(np.float16)
            )

            if (
                start % 5120 == 0
                or start + 512 >= len(active)
            ):

                print(json.dumps({
                    "field": field,
                    "completed": min(
                        start + 512,
                        len(active)
                    ),
                    "total": len(active),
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

        np.savez_compressed(
            field_path,
            product_ids=unique_products,
            embeddings=product_embeddings[:, j],
            max_length=MAX_LENGTH
        )

    np.savez_compressed(
        cache_path,
        product_ids=unique_products,
        fields=np.asarray(fields),
        embeddings=product_embeddings,
        available=product_available,
        max_length=MAX_LENGTH
    )

    del model
    torch.cuda.empty_cache()

lookup = {
    int(pid): i
    for i, pid in enumerate(unique_products)
}

feature_names = []

for field in fields:

    for stat in [
        "mean",
        "max",
        "min",
        "top2",
        "std"
    ]:

        feature_names.append(
            f"{field}_{stat}"
        )

feature_names.extend([
    "best_field_mean",
    "best_field_min",
    "best_field_max",
    "cross_field_mean",
    "field_agreement",
    "title_available",
    "features_available",
    "description_available"
])

query_model = None

def review_texts(g):

    row = train[int(g)]

    values = [
        text(r.get("text", ""))
        for r in row["reviews"]
        if isinstance(r, dict)
    ]

    return [
        v for v in values if v
    ][:5] or [""]

def build_features(data, split):

    global query_model

    path = OUT / f"{split}_features.npz"

    if path.exists():

        cache = load(path)

        for key in [
            "candidates",
            "groups",
            "gold"
        ]:

            assert np.array_equal(
                cache[key],
                data[key]
            )

        assert np.array_equal(
            cache["feature_names"],
            np.asarray(feature_names)
        )

        print("Loaded features:", split)

        return cache["features"]

    if query_model is None:

        query_model = get_model(
            "query_encoder"
        )

    reviews = [
        review_texts(g)
        for g in data["groups"]
    ]

    counts = np.asarray([
        len(r) for r in reviews
    ])

    flat = [
        r
        for group in reviews
        for r in group
    ]

    query_vectors = encode(
        query_model,
        flat
    )

    offsets = np.concatenate([
        [0],
        np.cumsum(counts)
    ])

    n = len(data["groups"])

    features = np.zeros(
        (n, TOP, len(feature_names)),
        dtype=np.float32
    )

    for i in range(n):

        q = query_vectors[
            offsets[i]:offsets[i+1]
        ]

        ix = [
            lookup[int(pid)]
            for pid in data["candidates"][i]
        ]

        p = product_embeddings[ix].astype(
            np.float32
        )

        available = product_available[ix]

        similarity = np.einsum(
            "rh,cfh->crf",
            q,
            p
        )

        nr = len(q)

        columns = []

        for j in range(4):

            s = similarity[:, :, j]

            top2 = np.sort(
                s,
                axis=1
            )[:, -min(2, nr):].mean(axis=1)

            stats = [
                s.mean(axis=1),
                s.max(axis=1),
                s.min(axis=1),
                top2,
                s.std(axis=1)
            ]

            for value in stats:

                columns.append(
                    np.where(
                        available[:, j],
                        value,
                        np.nan
                    )
                )

        field_scores = np.where(
            available[:, None, 1:],
            similarity[:, :, 1:],
            -np.inf
        )

        best = field_scores.max(axis=2)

        missing = ~np.isfinite(best)

        best[missing] = (
            similarity[:, :, 0][missing]
        )

        valid_fields = available[:, 1:]

        cross_mean = (
            np.where(
                valid_fields[:, None, :],
                similarity[:, :, 1:],
                0.0
            ).sum(axis=(1, 2))
            / (
                nr * valid_fields.sum(axis=1)
            ).clip(min=1)
        )

        field_mean = similarity[
            :, :, 1:
        ].mean(axis=1)

        field_rank = np.full(
            field_mean.shape,
            TOP + 1,
            dtype=np.float32
        )

        for j in range(3):

            valid = np.flatnonzero(
                valid_fields[:, j]
            )

            order = valid[
                np.argsort(
                    -field_mean[valid, j],
                    kind="stable"
                )
            ]

            field_rank[order, j] = (
                np.arange(len(order)) + 1
            )

        agreement = (
            (field_rank <= 10).sum(axis=1)
            / valid_fields.sum(axis=1).clip(min=1)
        )

        columns.extend([
            best.mean(axis=1),
            best.min(axis=1),
            best.max(axis=1),
            cross_mean,
            agreement,
            available[:, 1].astype(np.float32),
            available[:, 2].astype(np.float32),
            available[:, 3].astype(np.float32)
        ])

        features[i] = np.column_stack(
            columns
        )

    assert not np.isinf(features).any()

    np.savez_compressed(
        path,
        candidates=data["candidates"],
        groups=data["groups"],
        gold=data["gold"],
        features=features,
        feature_names=np.asarray(
            feature_names
        )
    )

    print(
        "Saved:",
        split,
        features.shape
    )

    return features

tr_dense = build_features(tr, "tune")
va_dense = build_features(va, "holdout")

if query_model is not None:

    del query_model
    torch.cuda.empty_cache()

def nan_zscore(x):

    valid = np.isfinite(x)

    count = valid.sum(
        axis=1,
        keepdims=True
    ).clip(min=1)

    filled = np.where(
        valid, x, 0.0
    )

    mean = filled.sum(
        axis=1,
        keepdims=True
    ) / count

    diff = np.where(
        valid,
        x - mean,
        0.0
    )

    std = np.sqrt(
        (diff ** 2).sum(
            axis=1,
            keepdims=True
        ) / count
    )

    return np.where(
        valid,
        diff / (std + 1e-8),
        np.nan
    ).astype(np.float32)

def make_matrix(data, dense):

    full = dense[:, :, :5]

    return {
        "control": data["raw"],
        "single_view": np.concatenate([
            data["raw"],
            full,
            nan_zscore(full)
        ], axis=2),
        "multi_view": np.concatenate([
            data["raw"],
            dense,
            nan_zscore(dense)
        ], axis=2)
    }

Xtr = make_matrix(tr, tr_dense)
Xva = make_matrix(va, va_dense)

def ranks_of(ranked, gold):

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

baseline = ranks_of(
    va["all_ids"],
    va["gold"]
)

def metrics(ranks, reference=baseline):

    gain = (
        (reference > 10)
        & (ranks <= 10)
    )

    loss = (
        (reference <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def rank_scores(scores, protect=0):

    n = len(scores)

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (n, protect)
    )

    tail = np.argsort(
        -scores[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    order = np.concatenate(
        [prefix, tail],
        axis=1
    )

    ranked = np.concatenate([
        np.take_along_axis(
            va["candidates"],
            order,
            axis=1
        ),
        va["all_ids"][:, TOP:]
    ], axis=1)

    return ranks_of(
        ranked,
        va["gold"]
    ), ranked

print("\n===== V163 BASELINE =====")

print(json.dumps(
    metrics(baseline),
    indent=2
))

labels = (
    tr["candidates"]
    == tr["gold"][:, None]
).astype(np.int32)

valid = np.flatnonzero(
    labels.any(axis=1)
)

results = []
saved = {}
rank_bank = [baseline]

for mode in [
    "control",
    "single_view",
    "multi_view"
]:

    x = Xtr[mode]
    v = Xva[mode]

    dim = x.shape[2]

    print("\n===== TRAINING:", mode, "=====")
    print("Features:", dim)
    print("Training groups:", len(valid))

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=250,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=80,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.75,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    ranker.fit(
        x[valid].reshape(-1, dim),
        labels[valid].reshape(-1),
        group=np.full(
            len(valid),
            TOP,
            dtype=np.int32
        )
    )

    pred = ranker.predict(
        v.reshape(-1, dim)
    ).reshape(
        len(v),
        TOP
    )

    direct, _ = rank_scores(pred)

    score = (
        0.25 * zscore(
            va["base_scores"]
        )
        + 0.75 * zscore(pred)
    )

    fused, ranked = rank_scores(
        score,
        protect=5
    )

    importance = (
        ranker.booster_.feature_importance(
            importance_type="gain"
        )
    )

    result = {
        "mode": mode,
        "features": dim,
        "direct": metrics(direct),
        "fused": metrics(fused),
        "new_feature_importance_share": float(
            importance[150:].sum()
            / max(importance.sum(), 1e-8)
        )
    }

    results.append(result)

    rank_bank.extend([
        direct,
        fused
    ])

    saved[f"{mode}_scores"] = pred
    saved[f"{mode}_direct_ranks"] = direct
    saved[f"{mode}_fused_ranks"] = fused
    saved[f"{mode}_ranked"] = ranked

    ranker.booster_.save_model(
        str(OUT / f"{mode}.txt")
    )

    print(json.dumps(
        result,
        indent=2
    ))

print("\n===== V163 MATCHED ABLATION =====")

for row in results:
    print(json.dumps(row))

previous = load(
    O / "list_aware_reranker_v162/results.npz"
)

assert np.array_equal(
    previous["ids"],
    hold["ids"]
)

assert np.array_equal(
    previous["gold"],
    hold["gold"]
)

assert np.array_equal(
    previous["global_indices"],
    hold["global_indices"]
)

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

old_oracle = previous["global_oracle"]

new_oracle = np.minimum(
    old_oracle,
    oracle
)

oracle_summary = {
    "previous_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_R10": float(
        (new_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (new_oracle <= 10)
        ).sum()
    )
}

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold["gold"],
    global_indices=hold["global_indices"],
    candidates=va["candidates"],
    baseline_ranks=baseline,
    oracle_ranks=oracle,
    global_oracle=new_oracle,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": metrics(baseline),
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU inference and CPU ranking completed.")
print("Original checkpoints not modified.")
print("Development evaluation only.")
