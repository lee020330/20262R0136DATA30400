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
import torch.nn.functional as F
import lightgbm as lgb
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "bidirectional_alignment_v153"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_ROOT = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

BATCH = 8
MAX_LENGTH = 128

def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

def read_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

def flatten(x):
    if x is None:
        return ""
    if isinstance(x, dict):
        return " ".join(flatten(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return " ".join(flatten(v) for v in x)
    return str(x)

train = read_json(ROOT / "data/train_gold.json")
catalog = read_json(ROOT / "data/catalog.json")
product_ids = read_json(O / "product_ids.json")

catalog_map = {
    str(p["item_id"]): p
    for p in catalog
}

tune = read_npz(
    O / "independent_evidence_v121d2/tune_features.npz"
)

holdout = read_npz(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v143 = read_npz(
    O / "discriminative_prf_v143/results.npz"
)

assert np.array_equal(
    tune["feature_names"],
    holdout["feature_names"]
)

assert not (
    set(tune["global_indices"])
    & set(holdout["global_indices"])
)

assert not (
    set(tune["gold"])
    & set(holdout["gold"])
)

assert np.array_equal(
    holdout["ids"], v143["ids"]
)

assert np.array_equal(
    holdout["gold"], v143["gold"]
)

assert np.array_equal(
    holdout["global_indices"],
    v143["global_indices"]
)

for d in [tune, holdout]:
    assert d["mask"].all()

    for g, y in zip(
        d["global_indices"], d["gold"]
    ):
        assert (
            str(train[int(g)]["item_id"])
            == str(product_ids[int(y)])
        )

def fields(pid):
    row = catalog_map[str(product_ids[int(pid)])]

    return [
        " ".join([
            flatten(row.get("title")),
            flatten(row.get("store")),
            flatten(row.get("features"))
        ]).strip(),
        flatten(row.get("description")).strip()
    ]

field_cache = [
    fields(i) for i in range(len(product_ids))
]

feature_names = [
    "forward_core_mean",
    "forward_core_min",
    "forward_desc_mean",
    "forward_desc_min",
    "forward_best_mean",
    "forward_best_min",
    "reverse_core_mean",
    "reverse_core_max",
    "reverse_desc_mean",
    "reverse_desc_max",
    "reverse_best_mean",
    "reverse_best_max",
    "bidirectional_mean",
    "bidirectional_min",
    "forward_review_std",
    "bidirectional_review_std",
    "relative_forward_mean",
    "relative_forward_min",
    "relative_reverse_mean",
    "relative_bidirectional_mean",
    "relative_bidirectional_min",
    "relative_win_fraction",
    "relative_top10_fraction"
]

device = None
tokenizer = None
query_model = None
product_model = None

def load_models():
    global device
    global tokenizer
    global query_model
    global product_model

    if query_model is not None:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_ROOT / "query_encoder"),
        local_files_only=True
    )

    query_model = AutoModel.from_pretrained(
        str(MODEL_ROOT / "query_encoder"),
        local_files_only=True
    ).to(device).eval()

    product_model = AutoModel.from_pretrained(
        str(MODEL_ROOT / "product_encoder"),
        local_files_only=True
    ).to(device).eval()

    print("GPU:", torch.cuda.get_device_name(0))

@torch.inference_mode()
def encode(model, texts):
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_special_tokens_mask=True,
        return_tensors="pt"
    )

    special = batch.pop(
        "special_tokens_mask"
    ).to(device)

    batch = {
        k: v.to(device)
        for k, v in batch.items()
    }

    valid = (
        batch["attention_mask"].bool()
        & ~special.bool()
    )

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):
        hidden = model(
            **batch
        ).last_hidden_state

    hidden = F.normalize(
        hidden.float(), dim=-1
    )

    return hidden, valid

@torch.inference_mode()
def bidirectional(q, qm, p, pm):

    sim = torch.einsum(
        "rth,bsh->brts",
        q, p
    )

    forward = sim.masked_fill(
        ~pm[:, None, None, :],
        -1.0
    ).max(dim=-1).values

    forward = torch.where(
        qm[None, :, :],
        forward,
        0.0
    )

    forward = (
        forward.sum(dim=-1)
        / qm.sum(dim=-1).clamp(min=1)[None, :]
    )

    reverse = sim.masked_fill(
        ~qm[None, :, :, None],
        -1.0
    ).max(dim=-2).values

    reverse = torch.where(
        pm[:, None, :],
        reverse,
        0.0
    )

    reverse = (
        reverse.sum(dim=-1)
        / pm.sum(dim=-1).clamp(min=1)[:, None]
    )

    available = pm.any(dim=1)[:, None]

    forward = torch.where(
        available, forward, -1.0
    )

    reverse = torch.where(
        available, reverse, -1.0
    )

    return (
        forward.cpu().numpy(),
        reverse.cpu().numpy()
    )

def row_stats(a):
    return np.column_stack([
        a.mean(axis=1),
        a.min(axis=1)
    ])

def extract_query(candidate_ids, reviews):

    texts = [
        str(r.get("text", "") or "")
        for r in reviews
    ]

    texts = [
        t for t in texts if t.strip()
    ]

    if not texts:
        return np.zeros(
            (len(candidate_ids), len(feature_names)),
            dtype=np.float32
        )

    q, qm = encode(query_model, texts)

    available = qm.any(dim=1)

    if not available.any():
        return np.zeros(
            (len(candidate_ids), len(feature_names)),
            dtype=np.float32
        )

    q = q[available]
    qm = qm[available]

    forward_core = []
    forward_desc = []
    reverse_core = []
    reverse_desc = []

    for start in range(
        0, len(candidate_ids), BATCH
    ):

        batch_ids = candidate_ids[
            start:start + BATCH
        ]

        docs = [
            field_cache[int(pid)]
            for pid in batch_ids
        ]

        p, pm = encode(
            product_model,
            [x[0] for x in docs]
        )

        f, r = bidirectional(q, qm, p, pm)

        forward_core.append(f)
        reverse_core.append(r)

        del p, pm

        p, pm = encode(
            product_model,
            [x[1] for x in docs]
        )

        f, r = bidirectional(q, qm, p, pm)

        forward_desc.append(f)
        reverse_desc.append(r)

        del p, pm

    fc = np.concatenate(forward_core)
    fd = np.concatenate(forward_desc)
    rc = np.concatenate(reverse_core)
    rd = np.concatenate(reverse_desc)

    fb = np.maximum(fc, fd)
    rb = np.maximum(rc, rd)

    bi = np.maximum(
        0.5 * fc + 0.5 * rc,
        0.5 * fd + 0.5 * rd
    )

    fthreshold = np.quantile(
        fb, 0.9, axis=0
    )

    rthreshold = np.quantile(
        rb, 0.9, axis=0
    )

    bithreshold = np.quantile(
        bi, 0.9, axis=0
    )

    relative_f = fb - fthreshold
    relative_r = rb - rthreshold
    relative_bi = bi - bithreshold

    top10_idx = np.argsort(
        -bi, axis=0, kind="stable"
    )[:10]

    top10_mask = np.zeros_like(
        bi, dtype=bool
    )

    np.put_along_axis(
        top10_mask,
        top10_idx,
        True,
        axis=0
    )

    result = np.column_stack([
        fc.mean(axis=1),
        fc.min(axis=1),
        fd.mean(axis=1),
        fd.min(axis=1),
        fb.mean(axis=1),
        fb.min(axis=1),
        rc.mean(axis=1),
        rc.max(axis=1),
        rd.mean(axis=1),
        rd.max(axis=1),
        rb.mean(axis=1),
        rb.max(axis=1),
        bi.mean(axis=1),
        bi.min(axis=1),
        fb.std(axis=1),
        bi.std(axis=1),
        relative_f.mean(axis=1),
        relative_f.min(axis=1),
        relative_r.mean(axis=1),
        relative_bi.mean(axis=1),
        relative_bi.min(axis=1),
        (relative_bi > 0).mean(axis=1),
        top10_mask.mean(axis=1)
    ])

    return result.astype(np.float32)

def extract_dataset(name, d):

    path = OUT / f"{name}_features.npz"

    ids = d["ids"]
    groups = d["global_indices"]

    if path.exists():
        cache = read_npz(path)

        assert np.array_equal(
            cache["ids"], ids
        )

        assert np.array_equal(
            cache["global_indices"], groups
        )

        assert list(
            cache["feature_names"]
        ) == feature_names

        print("Loaded:", name)
        return cache["features"]

    load_models()

    result = np.zeros(
        (
            len(ids),
            ids.shape[1],
            len(feature_names)
        ),
        dtype=np.float32
    )

    start = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    for i, g in enumerate(groups):

        result[i] = extract_query(
            ids[i],
            train[int(g)]["reviews"]
        )

        if (i + 1) % 50 == 0:
            print(
                name,
                i + 1,
                "/",
                len(ids),
                "Elapsed:",
                round(
                    time.perf_counter() - start,
                    1
                )
            )

    assert np.isfinite(result).all()

    np.savez_compressed(
        path,
        ids=ids,
        global_indices=groups,
        features=result,
        feature_names=np.asarray(feature_names)
    )

    print(
        name,
        "Peak VRAM GB:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3
        )
    )

    return result

print("===== V153 FEATURE EXTRACTION =====")

tune_sem = extract_dataset("tune", tune)
hold_sem = extract_dataset("holdout", holdout)

query_model = None
product_model = None
torch.cuda.empty_cache()

def clean(x):
    return np.nan_to_num(
        x.astype(np.float32),
        nan=0,
        posinf=0,
        neginf=0
    )

def zscore(x):
    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

tune_raw = clean(tune["features"])
hold_raw = clean(holdout["features"])

def append_features(raw, sem, index):

    selected = sem[:, :, index]

    return np.concatenate([
        raw,
        selected,
        zscore(selected)
    ], axis=2).astype(np.float32)

configs = {
    "control": [],
    "forward": list(range(6)),
    "bidirectional": list(range(16)),
    "discriminative": list(range(23))
}

labels = (
    tune["ids"]
    == tune["gold"][:, None]
).astype(np.int32)

train_rows = labels.any(axis=1)

ids = holdout["ids"]
gold = holdout["gold"]
groups = holdout["global_indices"]
base = holdout["combined_scores"]

n, k = ids.shape

original_order = np.argsort(
    -base, axis=1, kind="stable"
)

reference_order = v143["base_order"]

def ranks_of(order):

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

reference = ranks_of(reference_order)

assert np.isclose(
    (reference <= 10).mean(),
    0.719
)

def evaluate(ranks):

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
            f"R@{j}": float(
                (ranks <= j).mean()
            )
            for j in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def protected_order(score):

    arranged = np.take_along_axis(
        score,
        original_order,
        axis=1
    )

    tail = np.argsort(
        -arranged[:, 5:],
        axis=1,
        kind="stable"
    ) + 5

    order = np.concatenate([
        np.broadcast_to(
            np.arange(5)[None, :],
            (n, 5)
        ),
        tail
    ], axis=1)

    return np.take_along_axis(
        original_order,
        order,
        axis=1
    )

print("\n===== V153 MATCHED ABLATION =====")

results = []
orders = {}
predictions = {}

rank_bank = [
    reference,
    ranks_of(original_order)
]

for name, index in configs.items():

    if not index:
        xt = tune_raw
        xv = hold_raw
    else:
        xt = append_features(
            tune_raw, tune_sem, index
        )
        xv = append_features(
            hold_raw, hold_sem, index
        )

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        lambdarank_truncation_level=13,
        label_gain=[0, 1],
        n_estimators=250,
        learning_rate=0.025,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        reg_alpha=1.0,
        reg_lambda=5.0,
        colsample_bytree=0.75,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    )

    model.fit(
        xt[train_rows].reshape(
            -1, xt.shape[2]
        ),
        labels[train_rows].reshape(-1),
        group=np.full(
            int(train_rows.sum()),
            xt.shape[1],
            dtype=np.int32
        )
    )

    pred = model.predict(
        xv.reshape(-1, xv.shape[2])
    ).reshape(n, k)

    score = (
        0.25 * zscore(base)
        + 0.75 * zscore(pred)
    )

    order = protected_order(score)
    ranks = ranks_of(order)

    predictions[name] = pred
    orders[name] = order
    rank_bank.append(ranks)

    imp = model.booster_.feature_importance(
        importance_type="gain"
    )

    result = {
        "mode": name,
        "features": int(xv.shape[2]),
        "semantic_importance_share": float(
            imp[hold_raw.shape[2]:].sum()
            / max(imp.sum(), 1e-8)
        ),
        **evaluate(ranks)
    }

    results.append(result)

    print(json.dumps(result))

    model.booster_.save_model(
        str(OUT / f"{name}.txt")
    )

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V153 ORACLE =====")
print(json.dumps(
    evaluate(oracle), indent=2
))

previous = read_npz(
    O / "discriminative_phrase_v151/results.npz"
)

assert np.array_equal(
    groups, previous["global_indices"]
)

assert np.array_equal(
    gold, previous["gold"]
)

old_oracle = previous["global_oracle"]

global_oracle = np.minimum(
    old_oracle, oracle
)

oracle_summary = {
    "previous_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_R10": float(
        (global_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (oracle <= 10)
        ).sum()
    )
}

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary, indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=ids,
    gold=gold,
    global_indices=groups,
    oracle_ranks=oracle,
    global_oracle=global_oracle,
    **{
        f"pred_{name}": pred
        for name, pred in predictions.items()
    },
    **{
        f"order_{name}": order
        for name, order in orders.items()
    }
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump({
        "results": results,
        "oracle": evaluate(oracle),
        "global_oracle": oracle_summary
    }, f, indent=2)

print("\nSaved:", OUT)
print("Separate tune training completed.")
print("Development evaluation only.")
