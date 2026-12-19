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
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "large_scale_boundary_v184"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 42
BATCH = 64
EPOCHS = 10
PATIENCE = 3
HIDDEN = 64
LR = 3e-4

assert torch.cuda.is_available()

device = torch.device("cuda")

def seed_all():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

seed_all()

def load(path):

    with np.load(path, allow_pickle=False) as z:
        return {
            k: z[k]
            for k in z.files
        }

def read(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def require(ok, message):

    if not ok:
        raise RuntimeError(message)

train_data = load(
    O / "large_scale_lexical_v172/training_features.npz"
)

query_cache = load(
    O / "large_scale_dense_v173/all_query_embeddings.npz"
)

product_cache = load(
    O / "large_scale_dense_v173/full_product_embeddings.npz"
)

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v183 = load(
    O / "candidate_transformer_v183/results.npz"
)

records = read(
    ROOT / "data/train_gold.json"
)

pids = read(
    O / "product_ids.json"
)

product_lookup = {
    str(p): i
    for i, p in enumerate(pids)
}

groups = train_data["groups"].reshape(-1)

sizes = train_data["sizes"].reshape(-1)

require(
    len(groups) == len(sizes),
    "Training group count mismatch"
)

require(
    np.all(sizes == 32),
    "Expected 32 candidates per training group"
)

N = len(groups)

K = 32

train_ids = train_data[
    "candidate_ids"
].reshape(N, K)

train_labels = train_data[
    "labels"
].reshape(N, K)

lex_train = train_data[
    "features"
].reshape(N, K, -1).astype(np.float32)

D = lex_train.shape[-1]

require(
    D == 32,
    "Expected 32 lexical features"
)

require(
    np.all(train_labels.sum(axis=1) == 1),
    "Invalid positive label count"
)

train_target = train_labels.argmax(
    axis=1
)

train_gold = train_ids[
    np.arange(N),
    train_target
]

require(
    np.array_equal(
        train_gold,
        np.asarray([
            product_lookup[
                str(records[int(g)]["item_id"])
            ]
            for g in groups
        ])
    ),
    "Training gold mapping mismatch"
)

require(
    not np.intersect1d(
        groups,
        tune["global_indices"]
    ).size,
    "Train/tune query overlap"
)

require(
    not np.intersect1d(
        groups,
        hold["global_indices"]
    ).size,
    "Train/holdout query overlap"
)

require(
    not np.intersect1d(
        train_gold,
        tune["gold"]
    ).size,
    "Train/tune product overlap"
)

require(
    not np.intersect1d(
        train_gold,
        hold["gold"]
    ).size,
    "Train/holdout product overlap"
)

require(
    not np.intersect1d(
        tune["gold"],
        hold["gold"]
    ).size,
    "Tune/holdout product overlap"
)

require(
    np.array_equal(
        product_cache["product_ids"],
        np.arange(len(pids))
    ),
    "Product embedding mapping mismatch"
)

query_lookup = {
    int(g): i
    for i, g in enumerate(
        query_cache["groups"]
    )
}

P = F.normalize(
    torch.as_tensor(
        product_cache["vectors"],
        dtype=torch.float32,
        device=device
    ),
    dim=-1
)

@torch.inference_mode()
def dense_features(
    query_groups,
    candidates
):

    result = []

    for start in range(
        0,
        len(candidates),
        BATCH
    ):

        end = min(
            start + BATCH,
            len(candidates)
        )

        rows = np.asarray([
            query_lookup[int(g)]
            for g in query_groups[
                start:end
            ]
        ])

        q = F.normalize(
            torch.as_tensor(
                query_cache["vectors"][rows],
                dtype=torch.float32,
                device=device
            ),
            dim=-1
        )

        available = torch.as_tensor(
            query_cache["available"][rows],
            dtype=torch.bool,
            device=device
        )

        require(
            available.any(dim=1).all().item(),
            "Query without review embeddings"
        )

        cc = torch.as_tensor(
            candidates[start:end],
            dtype=torch.long,
            device=device
        )

        p = P[cc]

        sim = torch.einsum(
            "brh,bch->bcr",
            q, p
        )

        mask = available[:, None, :]

        count = mask.sum(
            dim=-1
        ).clamp_min(1)

        mean = (
            sim.masked_fill(
                ~mask, 0
            ).sum(dim=-1)
            / count
        )

        maximum = sim.masked_fill(
            ~mask, -1e4
        ).max(dim=-1).values

        minimum = sim.masked_fill(
            ~mask, 1e4
        ).min(dim=-1).values

        variance = (
            (
                sim - mean.unsqueeze(-1)
            ).square().masked_fill(
                ~mask, 0
            ).sum(dim=-1)
            / count
        )

        std = variance.sqrt()

        pooled = (
            0.5 * mean
            + 0.5 * maximum
        )

        features = torch.stack([
            mean,
            maximum,
            minimum,
            std,
            pooled
        ], dim=-1)

        result.append(
            features.cpu().numpy()
        )

    values = np.concatenate(
        result,
        axis=0
    ).astype(np.float32)

    require(
        np.isfinite(values).all(),
        "Nonfinite dense features"
    )

    return values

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
        ) + 1e-6
    )

def build_matrix(
    lexical,
    query_groups,
    candidate_ids
):

    semantic = dense_features(
        query_groups,
        candidate_ids
    )

    X = np.concatenate([
        lexical.astype(np.float32),
        semantic,
        zscore(lexical),
        zscore(semantic)
    ], axis=-1)

    prior = zscore(
        semantic[:, :, 4]
    )

    require(
        np.isfinite(X).all(),
        "Invalid combined features"
    )

    return (
        X.astype(np.float32),
        prior.astype(np.float32)
    )

def load_dev(data, split):

    cache = load(
        O / "large_scale_lexical_v172"
        / f"{split}_features.npz"
    )

    require(
        np.array_equal(
            cache["ids"],
            data["ids"]
        ),
        split + ": candidate mismatch"
    )

    require(
        np.array_equal(
            cache["groups"].reshape(-1),
            data["global_indices"].reshape(-1)
        ),
        split + ": query mismatch"
    )

    require(
        np.array_equal(
            cache["feature_names"],
            train_data["feature_names"]
        ),
        split + ": lexical schema mismatch"
    )

    return build_matrix(
        cache["features"],
        data["global_indices"],
        data["ids"]
    )

print("===== V184 DATA STATUS =====")

print(json.dumps({
    "training_queries": N,
    "training_candidates": K,
    "training_pairs": N * K,
    "lexical_features": D,
    "gpu": torch.cuda.get_device_name(0),
    "bert_inference": False,
    "bert_training": False
}, indent=2))

print("\n===== V184 CACHED FEATURE BUILD =====")

Xtrain, Btrain = build_matrix(
    lex_train,
    groups,
    train_ids
)

Xtune, Btune = load_dev(
    tune,
    "tune"
)

Xhold, Bhold = load_dev(
    hold,
    "holdout"
)

require(
    Xtrain.shape[-1] == 74,
    "Expected 74 input features"
)

require(
    Xtune.shape[-1]
    == Xhold.shape[-1]
    == Xtrain.shape[-1],
    "Train/evaluation dimension mismatch"
)

def rank_ids(ids, scores):

    return np.take_along_axis(
        ids,
        np.argsort(
            -scores,
            axis=1,
            kind="stable"
        ),
        axis=1
    )

def ranks_of(ranked, gold):

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

def metrics(ranks, baseline):

    gain = (
        (baseline > 10)
        & (ranks <= 10)
    )

    loss = (
        (baseline <= 10)
        & (ranks > 10)
    )

    return {
        **{
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [
                1, 5, 10, 20,
                30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

yt = tune["gold"].reshape(-1)
yh = hold["gold"].reshape(-1)

tune_reference = rank_ids(
    tune["ids"],
    tune["combined_oof"]
)

hold_reference = v171[
    "best_ranked"
]

for d in [v171, v183]:

    require(
        np.array_equal(
            d["ids"], hold["ids"]
        ),
        "Holdout candidate mismatch"
    )

    require(
        np.array_equal(
            d["global_indices"].reshape(-1),
            hold["global_indices"].reshape(-1)
        ),
        "Holdout query mismatch"
    )

    require(
        np.array_equal(
            d["gold"].reshape(-1), yh
        ),
        "Holdout gold mismatch"
    )

base_t = ranks_of(
    tune_reference, yt
)

base_h = ranks_of(
    hold_reference, yh
)

require(
    np.isclose(
        (base_h <= 10).mean(),
        0.740
    ),
    "V171 baseline mismatch"
)

class ResidualRanker(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(dim, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, 1)
        )

        nn.init.zeros_(
            self.network[-1].weight
        )

        nn.init.zeros_(
            self.network[-1].bias
        )

    def forward(self, x, base):

        delta = self.network(
            x
        ).squeeze(-1)

        return base + delta, delta

def boundary_loss(
    scores,
    delta,
    target,
    mode
):

    ce = F.cross_entropy(
        scores,
        target
    )

    regularization = (
        0.01 * delta.square().mean()
    )

    if mode == "listwise":

        return ce + regularization

    positive = scores.gather(
        1,
        target[:, None]
    ).squeeze(1)

    negative_mask = (
        torch.arange(
            scores.shape[1],
            device=scores.device
        )[None, :]
        == target[:, None]
    )

    negatives = scores.masked_fill(
        negative_mask,
        -1e4
    )

    ordered = negatives.sort(
        dim=1,
        descending=True
    ).values

    boundary = ordered[
        :, 7:12
    ]

    boundary_penalty = F.softplus(
        boundary
        - positive[:, None]
        + 0.15
    ).mean()

    return (
        0.5 * ce
        + 0.5 * boundary_penalty
        + regularization
    )

def normalize_features(X, mean, std):

    return np.clip(
        (X - mean) / std,
        -8.0,
        8.0
    ).astype(np.float32)

@torch.inference_mode()
def predict(
    model,
    X,
    base
):

    model.eval()

    result = []

    for start in range(
        0, len(X), BATCH
    ):

        end = min(
            start + BATCH,
            len(X)
        )

        x = torch.as_tensor(
            X[start:end],
            device=device
        )

        b = torch.as_tensor(
            base[start:end],
            device=device
        )

        scores, _ = model(
            x, b
        )

        result.append(
            scores.cpu().numpy()
        )

    return np.concatenate(
        result,
        axis=0
    )

def fuse(
    candidate_ids,
    scores,
    reference,
    alpha
):

    result = reference.copy()

    if alpha == 0:

        return result

    for i in range(len(result)):

        lookup = {
            int(p): j
            for j, p in enumerate(
                candidate_ids[i]
            )
        }

        positions = np.asarray([
            j
            for j, p in enumerate(
                reference[i]
            )
            if int(p) in lookup
        ], dtype=np.int32)

        products = reference[
            i, positions
        ]

        cols = np.asarray([
            lookup[int(p)]
            for p in products
        ])

        a = -np.log(
            positions + 1.0
        )

        b = scores[i, cols]

        a = (
            a - a.mean()
        ) / max(a.std(), 1e-6)

        b = (
            b - b.mean()
        ) / max(b.std(), 1e-6)

        signal = (
            (1 - alpha) * a
            + alpha * b
        )

        mutable = np.flatnonzero(
            positions >= 5
        )

        order = mutable[
            np.argsort(
                -signal[mutable],
                kind="stable"
            )
        ]

        result[
            i, positions[mutable]
        ] = products[order]

    return result

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.10,
    random_state=SEED
)

fit_rows, internal_val = next(
    splitter.split(
        Xtrain,
        groups=train_gold
    )
)

require(
    not np.intersect1d(
        train_gold[fit_rows],
        train_gold[internal_val]
    ).size,
    "Internal validation overlap"
)

rng = np.random.default_rng(SEED)

fit_rows = rng.permutation(
    fit_rows
)

ALPHAS = [
    0.0,
    0.05,
    0.10,
    0.20,
    0.35
]

configs = [
    ("train_3000_listwise", 3000, "listwise"),
    ("train_3000_boundary", 3000, "boundary"),
    ("train_large_boundary", len(fit_rows), "boundary")
]

saved = {}
reports = []
rank_bank = [base_h]

print("\n===== V184 TRAINING PLAN =====")

print(json.dumps({
    "input_features": Xtrain.shape[-1],
    "fit_queries": len(fit_rows),
    "internal_validation": len(internal_val),
    "external_tune": len(Xtune),
    "holdout": len(Xhold),
    "configs": configs
}, indent=2))

for name, size, mode in configs:

    seed_all()

    rows = fit_rows[
        :min(size, len(fit_rows))
    ]

    mean = Xtrain[rows].mean(
        axis=(0, 1),
        keepdims=True
    )

    std = Xtrain[rows].std(
        axis=(0, 1),
        keepdims=True
    ).clip(min=1e-5)

    X = normalize_features(
        Xtrain[rows],
        mean,
        std
    )

    Xv = normalize_features(
        Xtrain[internal_val],
        mean,
        std
    )

    Xd = normalize_features(
        Xtune,
        mean,
        std
    )

    Xh = normalize_features(
        Xhold,
        mean,
        std
    )

    target = train_target[rows]

    base = Btrain[rows]

    model = ResidualRanker(
        X.shape[-1]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )

    torch.cuda.reset_peak_memory_stats()

    best = None
    stale = 0

    epoch_rng = np.random.default_rng(
        SEED
    )

    print(
        "\n===== V184 TRAIN:",
        name, "=====",
        flush=True
    )

    for epoch in range(
        EPOCHS + 1
    ):

        losses = []

        if epoch > 0:

            model.train()

            order = epoch_rng.permutation(
                len(rows)
            )

            for start in range(
                0,
                len(order),
                BATCH
            ):

                ix = order[
                    start:start+BATCH
                ]

                batch_x = torch.as_tensor(
                    X[ix],
                    device=device
                )

                batch_base = torch.as_tensor(
                    base[ix],
                    device=device
                )

                batch_y = torch.as_tensor(
                    target[ix],
                    dtype=torch.long,
                    device=device
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                scores, delta = model(
                    batch_x,
                    batch_base
                )

                loss = boundary_loss(
                    scores,
                    delta,
                    batch_y,
                    mode
                )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

                losses.append(
                    float(loss.item())
                )

        val_scores = predict(
            model,
            Xv,
            Btrain[internal_val]
        )

        val_ranked = rank_ids(
            train_ids[internal_val],
            val_scores
        )

        val_ranks = ranks_of(
            val_ranked,
            train_gold[internal_val]
        )

        tune_scores = predict(
            model,
            Xd,
            Btune
        )

        tune_direct = ranks_of(
            rank_ids(
                tune["ids"],
                tune_scores
            ),
            yt
        )

        choices = []

        for alpha in ALPHAS:

            ranked = fuse(
                tune["ids"],
                tune_scores,
                tune_reference,
                alpha
            )

            ranks = ranks_of(
                ranked,
                yt
            )

            choices.append({
                "alpha": alpha,
                **metrics(
                    ranks,
                    base_t
                )
            })

        selected = max(
            choices,
            key=lambda r: (
                r["R@10"],
                r["R@20"],
                -r["alpha"]
            )
        )

        report = {
            "model": name,
            "epoch": epoch,
            "train_queries": len(rows),
            "mean_loss": (
                float(np.mean(losses))
                if losses else None
            ),
            "internal_R10": float(
                (val_ranks <= 10).mean()
            ),
            "tune_direct_R10": float(
                (tune_direct <= 10).mean()
            ),
            "tune_fused_R10": selected["R@10"],
            "tune_fused_R20": selected["R@20"],
            "alpha": selected["alpha"],
            "gain": selected["gain"],
            "loss": selected["loss"],
            "peak_vram_gb": round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                3
            )
        }

        print(
            json.dumps(report),
            flush=True
        )

        key = (
            selected["R@10"],
            selected["R@20"],
            float(
                (val_ranks <= 10).mean()
            )
        )

        if best is None or key > best["key"]:

            best = {
                "key": key,
                "epoch": epoch,
                "alpha": selected["alpha"],
                "validation": report,
                "state_dict": {
                    k: v.detach().cpu().clone()
                    for k, v in
                    model.state_dict().items()
                }
            }

            stale = 0

        else:

            stale += 1

        if stale >= PATIENCE:

            print("Early stopping.")

            break

    model.load_state_dict(
        best["state_dict"]
    )

    hold_scores = predict(
        model,
        Xh,
        Bhold
    )

    direct_ranked = rank_ids(
        hold["ids"],
        hold_scores
    )

    direct_ranks = ranks_of(
        direct_ranked,
        yh
    )

    fused_ranked = fuse(
        hold["ids"],
        hold_scores,
        hold_reference,
        best["alpha"]
    )

    fused_ranks = ranks_of(
        fused_ranked,
        yh
    )

    rank_bank.extend([
        direct_ranks,
        fused_ranks
    ])

    report = {
        "model": name,
        "loss_mode": mode,
        "training_queries": len(rows),
        "best_epoch": best["epoch"],
        "selected_alpha": best["alpha"],
        "validation": best["validation"],
        "holdout_direct": metrics(
            direct_ranks,
            base_h
        ),
        "holdout_fused": metrics(
            fused_ranks,
            base_h
        )
    }

    reports.append(report)

    saved[f"{name}_scores"] = hold_scores

    saved[f"{name}_direct_ranks"] = direct_ranks

    saved[f"{name}_fused_ranks"] = fused_ranks

    saved[f"{name}_ranked"] = fused_ranked

    torch.save({
        "state_dict": best["state_dict"],
        "input_dim": X.shape[-1],
        "hidden": HIDDEN,
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "alpha": best["alpha"],
        "best_epoch": best["epoch"],
        "loss_mode": mode,
        "training_queries": len(rows)
    }, OUT / f"{name}_best.pt")

    print(
        "\n===== V184 HOLDOUT:",
        name,
        "====="
    )

    print(json.dumps(
        report,
        indent=2
    ))

    del model
    del optimizer
    del X, Xv, Xd, Xh

    torch.cuda.empty_cache()

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

old_oracle = v183[
    "global_oracle"
]

global_oracle = np.minimum(
    old_oracle,
    oracle
)

oracle_report = {
    "previous_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_R10": float(
        (global_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (global_oracle <= 10)
        ).sum()
    )
}

print("\n===== V184 FINAL COMPARISON =====")

for report in reports:

    print(json.dumps(report))

print("\n===== V184 GLOBAL ORACLE =====")

print(json.dumps(
    oracle_report,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=yh,
    global_indices=hold["global_indices"],
    baseline_ranks=base_h,
    reference_ranked=hold_reference,
    oracle_ranks=oracle,
    global_oracle=global_oracle,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline_R10": float(
            (base_h <= 10).mean()
        ),
        "results": reports,
        "global_oracle": oracle_report,
        "elapsed_seconds": round(
            time.perf_counter() - START,
            2
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("No new BERT training.")
print("No new BERT inference.")
print("No test inference.")
print("No Kaggle submission.")
