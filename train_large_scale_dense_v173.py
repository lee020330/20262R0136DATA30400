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
import copy
import time
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "large_scale_dense_v173"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 3
BATCH = 64
LR = 3e-4
TEMPERATURE = 0.05

START = time.perf_counter()

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def save_npz(path, **kwargs):
    tmp = path.with_name(
        path.stem + ".tmp.npz"
    )
    np.savez_compressed(tmp, **kwargs)
    os.replace(tmp, path)

SOURCE = ROOT / "evaluate_multiview_dense_v163.py"

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

marker = 'cache_path = OUT / "product_embeddings.npz"'

assert marker in source

ns = {
    "__file__": str(SOURCE),
    "__name__": "__v173__"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(SOURCE),
        "exec"
    ),
    ns
)

train = ns["train"]
pids = ns["pids"]
text = ns["text"]
encode = ns["encode"]
get_model = ns["get_model"]
product_views = ns["product_views"]
device = ns["device"]

tune = ns["tune"]
hold = ns["hold"]

training = load(
    O / "large_scale_lexical_v172/training_features.npz"
)

cached_products = load(
    O / "multiview_dense_v163/product_embeddings.npz"
)

cached_queries = load(
    O / "residual_dense_v165/query_embeddings.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v172 = load(
    O / "large_scale_lexical_v172/results.npz"
)

groups = training["groups"].reshape(-1)
sizes = training["sizes"]

assert (sizes == 32).all()

train_candidates = training[
    "candidate_ids"
].reshape(-1, 32)

train_labels = training[
    "labels"
].reshape(-1, 32)

assert (train_labels.sum(axis=1) == 1).all()

train_targets = train_labels.argmax(
    axis=1
)

train_gold = train_candidates[
    np.arange(len(groups)),
    train_targets
]

for g, y in zip(groups, train_gold):

    assert (
        train[int(g)]["item_id"]
        == pids[int(y)]
    )

for d in [tune, hold]:

    assert not np.intersect1d(
        groups,
        d["global_indices"]
    ).size

    assert not np.intersect1d(
        train_gold,
        d["gold"]
    ).size

    assert d["mask"].all()

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

for d in [v171, v172]:

    assert np.array_equal(
        d["ids"],
        hold["ids"]
    )

    assert np.array_equal(
        d["gold"].reshape(-1),
        hold["gold"].reshape(-1)
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        hold["global_indices"].reshape(-1)
    )

assert int(
    cached_products["max_length"].item()
) == 128

assert str(
    cached_products["fields"][0]
) == "full"

HIDDEN = cached_products[
    "embeddings"
].shape[-1]

print("\n===== V173 DATA STATUS =====")

print(json.dumps({
    "training_queries": len(groups),
    "training_candidates": list(
        train_candidates.shape
    ),
    "cached_products": len(
        cached_products["product_ids"]
    ),
    "hidden": HIDDEN,
    "gpu": torch.cuda.get_device_name(0)
}, indent=2))

def build_product_cache():

    path = OUT / "full_product_embeddings.npz"

    all_ids = np.arange(
        len(pids),
        dtype=np.int32
    )

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["product_ids"],
            all_ids
        )

        assert cache["vectors"].shape == (
            len(pids), HIDDEN
        )

        return cache["vectors"]

    vectors = np.zeros(
        (len(pids), HIDDEN),
        dtype=np.float16
    )

    available = np.zeros(
        len(pids),
        dtype=bool
    )

    cached_ids = cached_products[
        "product_ids"
    ].astype(np.int32)

    vectors[cached_ids] = (
        cached_products["embeddings"][:, 0]
    )

    available[cached_ids] = True

    missing = np.flatnonzero(
        ~available
    )

    print(
        "Missing product embeddings:",
        len(missing)
    )

    if len(missing):

        model = get_model(
            "product_encoder"
        )

        for start in range(
            0, len(missing), 1024
        ):

            rows = missing[
                start:start+1024
            ]

            values = [
                product_views(int(pid))[0]
                for pid in rows
            ]

            vectors[rows] = encode(
                model, values
            ).astype(np.float16)

            available[rows] = True

            print(json.dumps({
                "stage": "product_encoding",
                "completed": int(
                    available.sum()
                ),
                "total": len(pids),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

        del model
        torch.cuda.empty_cache()

    assert available.all()
    assert np.isfinite(vectors).all()

    save_npz(
        path,
        product_ids=all_ids,
        vectors=vectors
    )

    return vectors

product_vectors = build_product_cache()

def reviews(g):

    values = [
        text(r.get("text", ""))
        for r in train[int(g)]["reviews"]
        if isinstance(r, dict)
    ]

    return [
        r for r in values if r
    ][:5] or [""]

all_groups = np.concatenate([
    groups,
    tune["global_indices"].reshape(-1),
    hold["global_indices"].reshape(-1)
])

assert len(np.unique(all_groups)) == len(all_groups)

def build_query_cache():

    path = OUT / "all_query_embeddings.npz"

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["groups"],
            all_groups
        )

        assert cache["vectors"].shape == (
            len(all_groups), 5, HIDDEN
        )

        return (
            cache["vectors"],
            cache["available"]
        )

    vectors = np.zeros(
        (len(all_groups), 5, HIDDEN),
        dtype=np.float16
    )

    available = np.zeros(
        (len(all_groups), 5),
        dtype=bool
    )

    done = np.zeros(
        len(all_groups),
        dtype=bool
    )

    lookup = {
        int(g): i
        for i, g in enumerate(
            cached_queries["groups"]
        )
    }

    for i, g in enumerate(all_groups):

        j = lookup.get(int(g))

        if j is not None:

            vectors[i] = (
                cached_queries["vectors"][j]
            )

            available[i] = (
                cached_queries["available"][j]
            )

            done[i] = True

    missing = np.flatnonzero(~done)

    print(
        "Missing query groups:",
        len(missing)
    )

    if len(missing):

        model = get_model(
            "query_encoder"
        )

        for start in range(
            0, len(missing), 256
        ):

            rows = missing[
                start:start+256
            ]

            rr = [
                reviews(all_groups[i])
                for i in rows
            ]

            flat = [
                r
                for group in rr
                for r in group
            ]

            emb = encode(
                model, flat
            ).astype(np.float16)

            offset = 0

            for i, values in zip(rows, rr):

                n = len(values)

                vectors[i, :n] = (
                    emb[offset:offset+n]
                )

                available[i, :n] = True
                done[i] = True

                offset += n

            if (
                start % 2048 == 0
                or start + 256 >= len(missing)
            ):

                print(json.dumps({
                    "stage": "query_encoding",
                    "completed": int(done.sum()),
                    "total": len(done),
                    "elapsed_seconds": round(
                        time.perf_counter() - START,
                        2
                    )
                }), flush=True)

        del model
        torch.cuda.empty_cache()

    assert done.all()
    assert available.any(axis=1).all()
    assert np.isfinite(vectors).all()

    save_npz(
        path,
        groups=all_groups,
        vectors=vectors,
        available=available
    )

    return vectors, available

query_vectors, query_available = (
    build_query_cache()
)

class ResidualProjection(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.down = nn.Linear(
            hidden, 128
        )

        self.up = nn.Linear(
            128, hidden
        )

        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):

        delta = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + delta,
            dim=-1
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

    return 0.5 * mean + 0.5 * maximum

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

        score = aggregate(
            q_new, p_new, mask
        )

        return score, q_new, p_new

def make_batch(
    query_rows,
    candidate_ids
):

    q = torch.as_tensor(
        query_vectors[query_rows].astype(
            np.float32
        ),
        device=device
    )

    p = torch.as_tensor(
        product_vectors[candidate_ids].astype(
            np.float32
        ),
        device=device
    )

    mask = torch.as_tensor(
        query_available[query_rows],
        dtype=torch.bool,
        device=device
    )

    return (
        F.normalize(q, dim=-1),
        F.normalize(p, dim=-1),
        mask
    )

n_train = len(groups)

tune_rows = np.arange(
    n_train,
    n_train + len(tune["gold"])
)

hold_rows = np.arange(
    n_train + len(tune["gold"]),
    len(all_groups)
)

@torch.inference_mode()
def predict(
    model,
    query_rows,
    candidate_ids,
    initial=False
):

    model.eval()

    result = []

    for start in range(
        0, len(query_rows), 32
    ):

        q, p, mask = make_batch(
            query_rows[start:start+32],
            candidate_ids[start:start+32]
        )

        if initial:

            score = aggregate(
                q, p, mask
            )

        else:

            score, _, _ = model(
                q, p, mask
            )

        result.append(
            score.cpu().numpy()
        )

    scores = np.concatenate(
        result,
        axis=0
    )

    assert np.isfinite(scores).all()

    return scores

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

def order_scores(ids, scores):

    order = np.argsort(
        -scores,
        axis=1,
        kind="stable"
    )

    return np.take_along_axis(
        ids, order, axis=1
    )

def ranks_of(ranked, gold):

    hits = ranked == gold.reshape(-1, 1)

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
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

tune_reference = order_scores(
    tune["ids"],
    tune["combined_oof"]
)

hold_reference = order_scores(
    hold["ids"],
    hold["combined_scores"]
)

tune_base = ranks_of(
    tune_reference,
    tune["gold"]
)

hold_base = ranks_of(
    hold_reference,
    hold["gold"]
)

final_reference = v171["best_ranked"]

final_base = ranks_of(
    final_reference,
    hold["gold"]
)

assert np.isclose(
    (hold_base <= 10).mean(),
    0.700
)

assert np.isclose(
    (final_base <= 10).mean(),
    0.740
)

def fuse(
    ids,
    scores,
    reference,
    alpha
):

    ranked = reference.copy()

    if alpha == 0.0:
        return ranked

    for i in range(len(ids)):

        lookup = {
            int(pid): j
            for j, pid in enumerate(ids[i])
        }

        positions = [
            j
            for j, pid in enumerate(reference[i])
            if int(pid) in lookup
        ]

        ordered = [
            int(reference[i, j])
            for j in positions
        ]

        cols = np.asarray([
            lookup[p]
            for p in ordered
        ])

        base_score = zscore(
            -np.log(
                np.arange(
                    1, len(cols) + 1
                )
            )[None, :]
        )[0]

        semantic_score = zscore(
            scores[i, cols][None, :]
        )[0]

        combined = (
            (1.0 - alpha) * base_score
            + alpha * semantic_score
        )

        mutable = np.asarray([
            j
            for j, pos in enumerate(positions)
            if pos >= 5
        ], dtype=np.int32)

        order = mutable[
            np.argsort(
                -combined[mutable],
                kind="stable"
            )
        ]

        ranked[
            i,
            np.asarray(positions)[mutable]
        ] = np.asarray(ordered)[order]

    return ranked

ALPHAS = [
    0.0,
    0.05,
    0.10,
    0.20,
    0.30
]

def select_alpha(scores):

    records = []

    for alpha in ALPHAS:

        ranked = fuse(
            tune["ids"],
            scores,
            tune_reference,
            alpha
        )

        ranks = ranks_of(
            ranked,
            tune["gold"]
        )

        records.append({
            "alpha": alpha,
            **metrics(ranks, tune_base)
        })

    return max(
        records,
        key=lambda x: (
            x["R@10"],
            -x["alpha"]
        )
    )

def evaluate_holdout(
    scores,
    alpha
):

    direct = ranks_of(
        order_scores(
            hold["ids"],
            scores
        ),
        hold["gold"]
    )

    combined_ranked = fuse(
        hold["ids"],
        scores,
        hold_reference,
        alpha
    )

    combined_ranks = ranks_of(
        combined_ranked,
        hold["gold"]
    )

    final_ranked = fuse(
        hold["ids"],
        scores,
        final_reference,
        alpha
    )

    final_ranks = ranks_of(
        final_ranked,
        hold["gold"]
    )

    return {
        "direct": metrics(
            direct, hold_base
        ),
        "combined_fusion": metrics(
            combined_ranks, hold_base
        ),
        "v171_fusion": metrics(
            final_ranks, final_base
        )
    }, direct, combined_ranks, final_ranks, final_ranked

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

initial_model = DenseRanker().to(device)

initial_tune = predict(
    initial_model,
    tune_rows,
    tune["ids"],
    initial=True
)

initial_hold = predict(
    initial_model,
    hold_rows,
    hold["ids"],
    initial=True
)

reproduced = predict(
    initial_model,
    tune_rows,
    tune["ids"]
)

assert np.max(
    np.abs(
        initial_tune - reproduced
    )
) < 1e-5

initial_config = select_alpha(
    initial_tune
)

initial_result, direct, fused, final, ranked = (
    evaluate_holdout(
        initial_hold,
        initial_config["alpha"]
    )
)

print("\n===== V173 INITIAL MODEL =====")

print(json.dumps({
    "selection": initial_config,
    **initial_result
}, indent=2))

results = []

rank_bank = [
    final_base,
    direct,
    fused,
    final
]

saved = {
    "initial_tune_scores": initial_tune,
    "initial_holdout_scores": initial_hold,
    "initial_direct_ranks": direct,
    "initial_fused_ranks": fused,
    "initial_v171_ranks": final
}

del initial_model

permutation = np.random.default_rng(
    SEED
).permutation(n_train)

for limit in [
    min(3000, n_train),
    n_train
]:

    name = f"train_{limit}"

    print("\n===== V173 TRAINING:", name, "=====")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = DenseRanker().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    best_state = copy.deepcopy(
        model.state_dict()
    )

    best_epoch = 0

    best_config = initial_config.copy()

    best_key = (
        best_config["R@10"],
        -best_config["alpha"]
    )

    chosen = permutation[:limit]

    for epoch in range(
        1, EPOCHS + 1
    ):

        model.train()

        shuffled = np.random.default_rng(
            SEED + epoch
        ).permutation(chosen)

        losses = []
        correct = 0
        count = 0

        epoch_start = time.perf_counter()

        torch.cuda.reset_peak_memory_stats()

        for start in range(
            0, len(shuffled), BATCH
        ):

            rows = shuffled[
                start:start+BATCH
            ]

            q, p, mask = make_batch(
                rows,
                train_candidates[rows]
            )

            target = torch.as_tensor(
                train_targets[rows],
                dtype=torch.long,
                device=device
            )

            with torch.no_grad():

                teacher = aggregate(
                    q, p, mask
                )

            score, q_new, p_new = model(
                q, p, mask
            )

            logits = score / TEMPERATURE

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

            residual = (
                (
                    (q_new - q) ** 2
                ).sum(dim=-1)[mask].mean()
                + (
                    (p_new - p) ** 2
                ).sum(dim=-1).mean()
            )

            loss = (
                contrast
                + 0.3 * distill
                + 0.1 * residual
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

            correct += int(
                (
                    score.argmax(dim=1)
                    == target
                ).sum()
            )

            count += len(rows)

        tune_scores = predict(
            model,
            tune_rows,
            tune["ids"]
        )

        selection = select_alpha(
            tune_scores
        )

        direct_tune = ranks_of(
            order_scores(
                tune["ids"],
                tune_scores
            ),
            tune["gold"]
        )

        report = {
            "model": name,
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "train_top1": correct / count,
            "tune_direct_R10": float(
                (direct_tune <= 10).mean()
            ),
            "selection": selection,
            "elapsed_seconds": round(
                time.perf_counter() - epoch_start,
                2
            ),
            "peak_vram_gb": round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                3
            )
        }

        print(json.dumps(report))

        key = (
            selection["R@10"],
            -selection["alpha"]
        )

        if key > best_key:

            best_key = key
            best_config = selection.copy()
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(
        best_state
    )

    torch.save({
        "state_dict": model.state_dict(),
        "hidden": HIDDEN,
        "best_epoch": best_epoch,
        "alpha": best_config["alpha"]
    }, OUT / f"{name}_best.pt")

    tune_scores = predict(
        model,
        tune_rows,
        tune["ids"]
    )

    hold_scores = predict(
        model,
        hold_rows,
        hold["ids"]
    )

    result, direct, fused, final, ranked = (
        evaluate_holdout(
            hold_scores,
            best_config["alpha"]
        )
    )

    report = {
        "model": name,
        "training_groups": limit,
        "best_epoch": best_epoch,
        "selected_alpha": best_config["alpha"],
        "tune_selection": best_config,
        **result
    }

    results.append(report)

    rank_bank.extend([
        direct,
        fused,
        final
    ])

    saved[f"{name}_tune_scores"] = tune_scores
    saved[f"{name}_holdout_scores"] = hold_scores
    saved[f"{name}_direct_ranks"] = direct
    saved[f"{name}_fused_ranks"] = fused
    saved[f"{name}_v171_ranks"] = final
    saved[f"{name}_ranked"] = ranked

    print("\n===== HOLDOUT:", name, "=====")

    print(json.dumps(
        report, indent=2
    ))

    del model
    del optimizer

    torch.cuda.empty_cache()

old_oracle = v172["global_oracle"]

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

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

print("\n===== V173 FINAL COMPARISON =====")

for report in results:
    print(json.dumps(report))

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

save_npz(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold["gold"],
    global_indices=hold["global_indices"],
    baseline_ranks=final_base,
    reference_ranked=final_reference,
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
        "initial": initial_result,
        "results": results,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Original BERT checkpoints not modified.")
print("Development evaluation only.")
