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
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "residual_dense_v165"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 5
TRAIN_BATCH = 16
LR = 3e-4
TEMPERATURE = 0.05
DISTILL_WEIGHT = 0.3
RESIDUAL_WEIGHT = 0.1

START = time.perf_counter()

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

SOURCE = ROOT / "evaluate_multiview_dense_v163.py"

assert SOURCE.exists()

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

marker = 'cache_path = OUT / "product_embeddings.npz"'

assert marker in source

namespace = {
    "__file__": str(SOURCE),
    "__name__": "__v165__"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(SOURCE),
        "exec"
    ),
    namespace
)

tr = namespace["tr"]
va = namespace["va"]
train = namespace["train"]
text = namespace["text"]
encode = namespace["encode"]
get_model = namespace["get_model"]
device = namespace["device"]

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

products = load(
    O / "multiview_dense_v163/product_embeddings.npz"
)

assert np.array_equal(
    products["fields"],
    np.asarray([
        "full",
        "title_store",
        "features",
        "description"
    ])
)

assert np.array_equal(
    products["product_ids"],
    namespace["unique_products"]
)

assert int(products["max_length"]) == 128

product_ids = products["product_ids"]

product_embeddings = products["embeddings"]
product_available = products["available"]

HIDDEN = product_embeddings.shape[-1]

lookup = {
    int(pid): j
    for j, pid in enumerate(product_ids)
}

print("===== V165 DATA STATUS =====")

print("GPU:", torch.cuda.get_device_name(0))
print("Hidden dimension:", HIDDEN)
print("Cached products:", len(product_ids))
print("Embedding shape:", product_embeddings.shape)

def review_texts(g):

    row = train[int(g)]

    rr = [
        text(r.get("text", ""))
        for r in row["reviews"]
        if isinstance(r, dict)
    ]

    return [
        r for r in rr if r
    ][:5] or [""]

def make_query_cache():

    path = OUT / "query_embeddings.npz"

    groups = np.concatenate([
        tr["groups"],
        va["groups"]
    ]).reshape(-1)

    assert len(np.unique(groups)) == len(groups)

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["groups"], groups
        )

        assert cache["vectors"].shape == (
            len(groups), 5, HIDDEN
        )

        return (
            cache["vectors"],
            cache["available"]
        )

    model = get_model("query_encoder")

    reviews = [
        review_texts(g)
        for g in groups
    ]

    flat = [
        r
        for rr in reviews
        for r in rr
    ]

    flat_vectors = encode(
        model, flat
    )

    vectors = np.zeros(
        (len(groups), 5, HIDDEN),
        dtype=np.float32
    )

    available = np.zeros(
        (len(groups), 5),
        dtype=bool
    )

    offset = 0

    for i, rr in enumerate(reviews):

        n = len(rr)

        vectors[i, :n] = (
            flat_vectors[offset:offset+n]
        )

        available[i, :n] = True

        offset += n

    assert offset == len(flat_vectors)
    assert np.isfinite(vectors).all()

    np.savez_compressed(
        path,
        groups=groups,
        vectors=vectors,
        available=available
    )

    del model
    torch.cuda.empty_cache()

    print("Saved query embedding cache.")

    return vectors, available

q_vectors, q_available = make_query_cache()

def prepare(data, offset):

    n, k = data["candidates"].shape

    product_rows = np.asarray([
        [
            lookup[int(pid)]
            for pid in row
        ]
        for row in data["candidates"]
    ], dtype=np.int32)

    assert np.array_equal(
        product_ids[product_rows],
        data["candidates"]
    )

    labels = (
        data["candidates"]
        == data["gold"][:, None]
    )

    targets = np.where(
        labels.any(axis=1),
        labels.argmax(axis=1),
        -1
    )

    return {
        **data,
        "q": q_vectors[offset:offset+n],
        "qm": q_available[offset:offset+n],
        "p_rows": product_rows,
        "targets": targets
    }

tr = prepare(tr, 0)
va = prepare(va, len(tr["gold"]))

assert not np.intersect1d(
    tr["groups"], va["groups"]
).size

assert not np.intersect1d(
    tr["gold"], va["gold"]
).size

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_rows, val_rows = next(
    splitter.split(
        tr["candidates"],
        groups=tr["gold"]
    )
)

train_rows = train_rows[
    tr["targets"][train_rows] >= 0
]

assert not np.intersect1d(
    tr["gold"][train_rows],
    tr["gold"][val_rows]
).size

print("Training eligible groups:", len(train_rows))
print("Validation groups:", len(val_rows))
print("Holdout groups:", len(va["gold"]))

class ResidualProjection(nn.Module):

    def __init__(self, hidden, bottleneck=128):

        super().__init__()

        self.down = nn.Linear(
            hidden, bottleneck
        )

        self.up = nn.Linear(
            bottleneck, hidden
        )

        nn.init.zeros_(
            self.up.weight
        )

        nn.init.zeros_(
            self.up.bias
        )

    def forward(self, x):

        delta = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + delta,
            dim=-1
        )

class DenseAdapter(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.query = ResidualProjection(
            hidden
        )

        self.product = ResidualProjection(
            hidden
        )

    def forward(
        self,
        q,
        p,
        qm,
        pm,
        mode
    ):

        q = self.query(q)
        p = self.product(p)

        scores = similarity(
            q, p, qm, pm, mode
        )

        return scores, q, p

def similarity(
    q, p, qm, pm, mode
):

    scores = torch.einsum(
        "brh,bcfh->bcrf",
        q,
        p
    )

    full = scores[..., 0]

    if mode == "full":

        review_scores = full

    else:

        field_scores = scores[..., 1:]

        field_mask = pm[
            :, :, None, 1:
        ]

        field_scores = field_scores.masked_fill(
            ~field_mask,
            -1e4
        )

        best = field_scores.max(
            dim=-1
        ).values

        any_field = pm[
            :, :, 1:
        ].any(dim=-1)

        best = torch.where(
            any_field[:, :, None],
            best,
            full
        )

        review_scores = (
            0.5 * full
            + 0.5 * best
        )

    mask = qm[:, None, :]

    mean = (
        review_scores.masked_fill(
            ~mask, 0.0
        ).sum(dim=-1)
        / mask.sum(dim=-1).clamp_min(1)
    )

    maximum = review_scores.masked_fill(
        ~mask, -1e4
    ).max(dim=-1).values

    return (
        0.5 * mean
        + 0.5 * maximum
    )

def make_batch(data, rows):

    p_rows = data["p_rows"][rows]

    q = torch.as_tensor(
        data["q"][rows],
        dtype=torch.float32,
        device=device
    )

    p = torch.as_tensor(
        product_embeddings[p_rows].astype(
            np.float32
        ),
        device=device
    )

    qm = torch.as_tensor(
        data["qm"][rows],
        dtype=torch.bool,
        device=device
    )

    pm = torch.as_tensor(
        product_available[p_rows],
        dtype=torch.bool,
        device=device
    )

    q = F.normalize(q, dim=-1)
    p = F.normalize(p, dim=-1)

    return q, p, qm, pm

def zscore(x):

    return (
        x - x.mean(
            axis=1,
            keepdims=True
        )
    ) / (
        x.std(
            axis=1,
            keepdims=True
        ) + 1e-8
    )

def ranks_of(ranked, gold):

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

def rank_scores(
    data,
    rows,
    scores,
    protect=0
):

    n = len(rows)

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
            data["candidates"][rows],
            order,
            axis=1
        ),
        data["all_ids"][rows, 50:]
    ], axis=1)

    return ranks_of(
        ranked,
        data["gold"][rows]
    )

def baseline_ranks(data, rows):

    return ranks_of(
        data["all_ids"][rows],
        data["gold"][rows]
    )

def metrics(ranks, reference):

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
            for k in [
                1, 5, 10, 20, 30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

@torch.inference_mode()
def predict(
    model,
    data,
    rows,
    mode,
    initial=False
):

    model.eval()

    result = []

    for start in range(
        0, len(rows), 32
    ):

        ix = rows[start:start+32]

        q, p, qm, pm = make_batch(
            data, ix
        )

        if initial:

            score = similarity(
                q, p, qm, pm, mode
            )

        else:

            score, _, _ = model(
                q, p, qm, pm, mode
            )

        result.append(
            score.cpu().numpy()
        )

    result = np.concatenate(
        result,
        axis=0
    )

    assert np.isfinite(result).all()

    return result

def evaluate(
    data,
    rows,
    scores,
    initial_scores
):

    reference = baseline_ranks(
        data, rows
    )

    base = zscore(
        data["base_scores"][rows]
    )

    direct = rank_scores(
        data,
        rows,
        scores
    )

    initial_direct = rank_scores(
        data,
        rows,
        initial_scores
    )

    fused = rank_scores(
        data,
        rows,
        0.75 * base
        + 0.25 * zscore(scores),
        protect=5
    )

    ensemble_score = (
        0.5 * zscore(initial_scores)
        + 0.5 * zscore(scores)
    )

    ensemble = rank_scores(
        data,
        rows,
        0.75 * base
        + 0.25 * zscore(ensemble_score),
        protect=5
    )

    result = {
        "baseline": metrics(
            reference, reference
        ),
        "direct": metrics(
            direct, initial_direct
        ),
        "fused": metrics(
            fused, reference
        ),
        "ensemble": metrics(
            ensemble, reference
        )
    }

    return result, direct, fused, ensemble

hold_rows = np.arange(
    len(va["gold"])
)

hold_base = baseline_ranks(
    va, hold_rows
)

print("\n===== V165 HOLDOUT BASELINE =====")

print(json.dumps(
    metrics(hold_base, hold_base),
    indent=2
))

results = []
saved = {}
rank_bank = [hold_base]

for mode in [
    "full",
    "multiview"
]:

    print("\n===== TRAINING MODE:", mode, "=====")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = DenseAdapter(
        HIDDEN
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    initial_val = predict(
        model,
        tr,
        val_rows,
        mode,
        initial=True
    )

    reproduced = predict(
        model,
        tr,
        val_rows,
        mode,
        initial=False
    )

    error = np.abs(
        initial_val - reproduced
    ).max()

    print(
        "Initial reproduction error:",
        float(error)
    )

    assert error < 1e-5

    initial_result, _, _, _ = evaluate(
        tr,
        val_rows,
        initial_val,
        initial_val
    )

    print(json.dumps({
        "mode": mode,
        "epoch": 0,
        "validation": initial_result
    }))

    best_epoch = 0

    best_key = (
        initial_result["fused"]["R@10"],
        initial_result["fused"]["R@20"]
    )

    best_state = copy.deepcopy(
        model.state_dict()
    )

    initial_state = copy.deepcopy(
        model.state_dict()
    )

    for epoch in range(
        1, EPOCHS + 1
    ):

        model.train()

        rng = np.random.default_rng(
            SEED + epoch
        )

        shuffled = rng.permutation(
            train_rows
        )

        losses = []
        contrast_losses = []
        distill_losses = []
        residual_losses = []
        correct = 0
        count = 0

        epoch_start = time.perf_counter()

        torch.cuda.reset_peak_memory_stats()

        for start in range(
            0, len(shuffled), TRAIN_BATCH
        ):

            ix = shuffled[
                start:start+TRAIN_BATCH
            ]

            q, p, qm, pm = make_batch(
                tr, ix
            )

            target = torch.as_tensor(
                tr["targets"][ix],
                dtype=torch.long,
                device=device
            )

            assert (target >= 0).all()

            with torch.no_grad():

                teacher = similarity(
                    q, p, qm, pm, mode
                )

            scores, q_new, p_new = model(
                q, p, qm, pm, mode
            )

            logits = scores / TEMPERATURE

            contrast = F.cross_entropy(
                logits, target
            )

            distill = F.kl_div(
                F.log_softmax(
                    logits, dim=1
                ),
                F.softmax(
                    teacher / TEMPERATURE,
                    dim=1
                ),
                reduction="batchmean"
            )

            q_change = (
                (q_new - q) ** 2
            ).sum(dim=-1)

            p_change = (
                (p_new - p) ** 2
            ).sum(dim=-1)

            residual = (
                q_change[qm].mean()
                + p_change[pm].mean()
            )

            loss = (
                contrast
                + DISTILL_WEIGHT * distill
                + RESIDUAL_WEIGHT * residual
            )

            assert torch.isfinite(loss)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            losses.append(
                float(loss.detach())
            )

            contrast_losses.append(
                float(contrast.detach())
            )

            distill_losses.append(
                float(distill.detach())
            )

            residual_losses.append(
                float(residual.detach())
            )

            correct += int(
                (
                    scores.argmax(dim=1)
                    == target
                ).sum()
            )

            count += len(ix)

        val_scores = predict(
            model,
            tr,
            val_rows,
            mode
        )

        result, _, _, _ = evaluate(
            tr,
            val_rows,
            val_scores,
            initial_val
        )

        report = {
            "mode": mode,
            "epoch": epoch,
            "mean_loss": float(
                np.mean(losses)
            ),
            "contrast_loss": float(
                np.mean(contrast_losses)
            ),
            "distill_loss": float(
                np.mean(distill_losses)
            ),
            "residual_loss": float(
                np.mean(residual_losses)
            ),
            "train_top1": correct / count,
            "peak_vram_gb": round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                3
            ),
            "elapsed_seconds": round(
                time.perf_counter() - epoch_start,
                2
            ),
            "validation": result
        }

        print(json.dumps(report))

        key = (
            result["fused"]["R@10"],
            result["fused"]["R@20"]
        )

        if key > best_key:

            best_key = key
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(
        best_state
    )

    torch.save({
        "state_dict": best_state,
        "hidden": HIDDEN,
        "bottleneck": 128,
        "mode": mode,
        "best_epoch": best_epoch,
        "temperature": TEMPERATURE
    }, OUT / f"{mode}_best.pt")

    hold_initial = predict(
        model,
        va,
        hold_rows,
        mode,
        initial=True
    )

    hold_trained = predict(
        model,
        va,
        hold_rows,
        mode
    )

    for tag, scores in [
        ("initial", hold_initial),
        ("trained", hold_trained)
    ]:

        result, direct, fused, ensemble = evaluate(
            va,
            hold_rows,
            scores,
            hold_initial
        )

        name = f"{mode}_{tag}"

        report = {
            "name": name,
            "best_epoch": (
                best_epoch
                if tag == "trained"
                else 0
            ),
            **result
        }

        results.append(report)

        saved[f"{name}_scores"] = scores
        saved[f"{name}_direct_ranks"] = direct
        saved[f"{name}_fused_ranks"] = fused
        saved[f"{name}_ensemble_ranks"] = ensemble

        rank_bank.extend([
            direct,
            fused,
            ensemble
        ])

        print("\n===== HOLDOUT:", name, "=====")
        print(json.dumps(
            report,
            indent=2
        ))

    del model
    del optimizer

    torch.cuda.empty_cache()

previous = load(
    O / "attribute_bm25_v164/results.npz"
)

hold_source = namespace["hold"]

assert np.array_equal(
    previous["ids"],
    hold_source["ids"]
)

assert np.array_equal(
    previous["gold"],
    va["gold"]
)

assert np.array_equal(
    previous["global_indices"],
    va["groups"]
)

assert np.array_equal(
    previous["candidates"],
    va["candidates"]
)

old_oracle = previous["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

new_oracle = np.minimum(
    old_oracle,
    oracle
)

print("\n===== V165 FINAL COMPARISON =====")

for result in results:
    print(json.dumps(result))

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
    ids=previous["ids"],
    candidates=va["candidates"],
    gold=va["gold"],
    global_indices=va["groups"],
    baseline_ranks=hold_base,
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
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Frozen BERT checkpoints not modified.")
print("Projection training completed.")
print("Development evaluation only.")
