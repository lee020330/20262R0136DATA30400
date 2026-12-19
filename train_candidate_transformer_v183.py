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
OUT = O / "candidate_transformer_v183"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 42
BATCH = 32
EPOCHS = 15
HIDDEN = 64
LR = 3e-4
PATIENCE = 4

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

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v180 = load(
    O / "discriminative_attributes_v180/results.npz"
)

assert np.array_equal(
    v171["ids"], hold["ids"]
)

assert np.array_equal(
    v171["global_indices"],
    hold["global_indices"]
)

assert np.array_equal(
    v171["gold"], hold["gold"]
)

assert np.array_equal(
    v180["ids"], hold["ids"]
)

assert np.array_equal(
    v180["global_indices"],
    hold["global_indices"]
)

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

assert np.array_equal(
    tune["feature_names"],
    hold["feature_names"]
)

assert tune["mask"].all()
assert hold["mask"].all()

v172 = load(
    O / "large_scale_lexical_v172/results.npz"
)

v173 = load(
    O / "large_scale_dense_v173/results.npz"
)

for d in [v172, v173]:

    assert np.array_equal(
        d["ids"], hold["ids"]
    )

    assert np.array_equal(
        d["global_indices"],
        hold["global_indices"]
    )

    assert np.array_equal(
        d["gold"], hold["gold"]
    )

def load_features(data, split):

    semantic = load(
        O / "bidirectional_alignment_v153"
        / f"{split}_features.npz"
    )

    attributes = load(
        O / "discriminative_attributes_v180"
        / f"{split}_features.npz"
    )

    for cache in [semantic, attributes]:

        assert np.array_equal(
            cache["ids"], data["ids"]
        )

        assert np.array_equal(
            cache["global_indices"],
            data["global_indices"]
        )

    lexical_cache = load(
        O / "large_scale_lexical_v172"
        / f"{split}_features.npz"
    )

    assert np.array_equal(
        lexical_cache["ids"],
        data["ids"]
    )

    assert np.array_equal(
        lexical_cache["groups"],
        data["global_indices"]
    )

    signals = []

    for source, keys in [
        (
            v172,
            [
                "train_3000",
                "train_18000"
            ]
        ),
        (
            v173,
            [
                "initial",
                "train_3000",
                "train_18000"
            ]
        )
    ]:

        for key in keys:

            values = source[
                f"{key}_{split}_scores"
            ]

            assert values.shape == (
                data["ids"].shape
            )

            signals.append(values)

    score_features = np.stack(
        signals, axis=-1
    )

    X = np.concatenate([
        data["features"],
        semantic["features"],
        attributes["features"],
        score_features
    ], axis=-1).astype(np.float32)

    assert X.shape[-1] == 218

    assert np.isfinite(X).all()

    names = (
        data["feature_names"].tolist()
        + [
            "semantic_" + x
            for x in semantic[
                "feature_names"
            ].tolist()
        ]
        + [
            "attribute_" + x
            for x in attributes[
                "feature_names"
            ].tolist()
        ]
        + [
            "lexical_3k",
            "lexical_18k",
            "dense_initial",
            "dense_3k",
            "dense_18k"
        ]
    )

    return X, names

Xt, names = load_features(
    tune, "tune"
)

Xh, hold_names = load_features(
    hold, "holdout"
)

assert names == hold_names

yt = tune["gold"].reshape(-1)
yh = hold["gold"].reshape(-1)

tune_hits = (
    tune["ids"] == yt[:, None]
)

hold_hits = (
    hold["ids"] == yh[:, None]
)

target_t = np.where(
    tune_hits.any(axis=1),
    tune_hits.argmax(axis=1),
    -1
)

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_rows, val_rows = next(
    split.split(
        Xt,
        groups=yt
    )
)

assert not np.intersect1d(
    yt[train_rows],
    yt[val_rows]
).size

fit_rows = train_rows[
    target_t[train_rows] >= 0
]

assert len(fit_rows) > 0

mean = Xt[fit_rows].mean(
    axis=(0, 1),
    keepdims=True
)

std = Xt[fit_rows].std(
    axis=(0, 1),
    keepdims=True
)

std = np.maximum(std, 1e-5)

Xt = np.clip(
    (Xt - mean) / std,
    -8,
    8
).astype(np.float32)

Xh = np.clip(
    (Xh - mean) / std,
    -8,
    8
).astype(np.float32)

Xt = torch.from_numpy(Xt)
Xh = torch.from_numpy(Xh)

D = Xt.shape[-1]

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

    hits = ranked == gold[:, None]

    return np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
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

tune_reference = rank_ids(
    tune["ids"],
    tune["combined_oof"]
)

hold_reference = v171["best_ranked"]

base_t = ranks_of(
    tune_reference,
    yt
)

base_h = ranks_of(
    hold_reference,
    yh
)

assert np.isclose(
    (base_h <= 10).mean(),
    0.740
)

def zscore(x):

    return (
        x - x.mean()
    ) / max(
        float(x.std()), 1e-6
    )

def fuse(ids, scores, reference, alpha):

    result = reference.copy()

    if alpha == 0:

        return result

    for i in range(len(ids)):

        lookup = {
            int(p): j
            for j, p in enumerate(ids[i])
        }

        positions = np.asarray([
            j
            for j, p in enumerate(
                reference[i]
            )
            if int(p) in lookup
        ])

        products = reference[
            i, positions
        ]

        cols = np.asarray([
            lookup[int(p)]
            for p in products
        ])

        a = zscore(
            -np.log(positions + 1.0)
        )

        b = zscore(
            scores[i, cols]
        )

        s = (
            (1 - alpha) * a
            + alpha * b
        )

        mutable = np.flatnonzero(
            positions >= 5
        )

        order = mutable[
            np.argsort(
                -s[mutable],
                kind="stable"
            )
        ]

        result[
            i, positions[mutable]
        ] = products[order]

    return result

class CandidateRanker(nn.Module):

    def __init__(self, mode):

        super().__init__()

        self.mode = mode

        self.projection = nn.Sequential(
            nn.Linear(D, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.10)
        )

        if mode == "attention":

            layer = nn.TransformerEncoderLayer(
                d_model=HIDDEN,
                nhead=4,
                dim_feedforward=128,
                dropout=0.10,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )

            self.context = nn.TransformerEncoder(
                layer,
                num_layers=2
            )

        elif mode == "mlp":

            self.context = nn.Sequential(
                nn.Linear(HIDDEN, 128),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(128, HIDDEN)
            )

        else:

            raise ValueError(mode)

        self.head = nn.Sequential(
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        h = self.projection(x)

        h = h + self.context(h)

        return self.head(h).squeeze(-1)

def ranking_loss(scores, target):

    return F.cross_entropy(
        scores,
        target
    )

@torch.inference_mode()
def predict(model, X, rows=None):

    model.eval()

    if rows is None:

        rows = np.arange(len(X))

    result = []

    for start in range(
        0, len(rows), BATCH
    ):

        index = rows[
            start:start+BATCH
        ]

        x = X[index].to(device)

        result.append(
            model(x).cpu().numpy()
        )

    result = np.concatenate(
        result, axis=0
    )

    assert np.isfinite(result).all()

    return result

print("===== V183 DATA STATUS =====")

print(json.dumps({
    "gpu": torch.cuda.get_device_name(0),
    "features": D,
    "candidates_per_query": Xt.shape[1],
    "train_queries": len(train_rows),
    "eligible_train_queries": len(fit_rows),
    "validation_queries": len(val_rows),
    "holdout_queries": len(Xh),
    "holdout_baseline_R10": float(
        (base_h <= 10).mean()
    ),
    "new_bert_inference": False
}, indent=2))

ALPHAS = [
    0.0, 0.10, 0.25,
    0.50, 0.75, 1.0
]

saved = {}
reports = []
rank_bank = [base_h]

for mode in ["mlp", "attention"]:

    seed_all()

    model = CandidateRanker(
        mode
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "\n===== V183 TRAIN:",
        mode, "====="
    )

    print("Parameters:", params)

    torch.cuda.reset_peak_memory_stats()

    initial_scores = predict(
        model,
        Xt,
        val_rows
    )

    initial_ranks = ranks_of(
        rank_ids(
            tune["ids"][val_rows],
            initial_scores
        ),
        yt[val_rows]
    )

    print(json.dumps({
        "epoch": 0,
        "validation_direct_R10": float(
            (initial_ranks <= 10).mean()
        ),
        "validation_baseline_R10": float(
            (base_t[val_rows] <= 10).mean()
        )
    }))

    best = None
    stale = 0

    rng = np.random.default_rng(SEED)

    for epoch in range(
        1, EPOCHS + 1
    ):

        model.train()

        order = rng.permutation(
            fit_rows
        )

        losses = []

        for start in range(
            0, len(order), BATCH
        ):

            rows = order[
                start:start+BATCH
            ]

            x = Xt[rows].to(device)

            target = torch.as_tensor(
                target_t[rows],
                dtype=torch.long,
                device=device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            scores = model(x)

            loss = ranking_loss(
                scores,
                target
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
            Xt,
            val_rows
        )

        val_direct = ranks_of(
            rank_ids(
                tune["ids"][val_rows],
                val_scores
            ),
            yt[val_rows]
        )

        choices = []

        for alpha in ALPHAS:

            ranked = fuse(
                tune["ids"][val_rows],
                val_scores,
                tune_reference[val_rows],
                alpha
            )

            ranks = ranks_of(
                ranked,
                yt[val_rows]
            )

            choices.append({
                "alpha": alpha,
                **metrics(
                    ranks,
                    base_t[val_rows]
                )
            })

        selected = max(
            choices,
            key=lambda x: (
                x["R@10"],
                x["R@20"],
                -x["alpha"]
            )
        )

        report = {
            "model": mode,
            "epoch": epoch,
            "mean_loss": float(
                np.mean(losses)
            ),
            "validation_direct_R10": float(
                (val_direct <= 10).mean()
            ),
            "validation_fused_R10":
                selected["R@10"],
            "validation_fused_R20":
                selected["R@20"],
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
                (val_direct <= 10).mean()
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

    torch.save({
        "mode": mode,
        "state_dict": best["state_dict"],
        "epoch": best["epoch"],
        "alpha": best["alpha"],
        "input_dim": D,
        "hidden": HIDDEN,
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "feature_names": names
    }, OUT / f"{mode}_best.pt")

    hold_scores = predict(
        model, Xh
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

    report = {
        "model": mode,
        "parameters": params,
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

    rank_bank.extend([
        direct_ranks,
        fused_ranks
    ])

    saved[f"{mode}_scores"] = hold_scores

    saved[f"{mode}_direct_ranks"] = (
        direct_ranks
    )

    saved[f"{mode}_direct_ranked"] = (
        direct_ranked
    )

    saved[f"{mode}_fused_ranks"] = (
        fused_ranks
    )

    saved[f"{mode}_ranked"] = (
        fused_ranked
    )

    print(
        "\n===== V183 HOLDOUT:",
        mode,
        "====="
    )

    print(json.dumps(
        report,
        indent=2
    ))

    del model
    del optimizer

    torch.cuda.empty_cache()

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

old_oracle = v180["global_oracle"]

global_oracle = np.minimum(
    oracle,
    old_oracle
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

print("\n===== V183 FINAL COMPARISON =====")

for report in reports:

    print(json.dumps(report))

print("\n===== V183 GLOBAL ORACLE =====")

print(json.dumps(
    oracle_report,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=yh,
    global_indices=hold["global_indices"],
    reference_ranked=hold_reference,
    baseline_ranks=base_h,
    train_rows=train_rows,
    val_rows=val_rows,
    feature_names=np.asarray(names),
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
print("GPU ranking training completed.")
print("No new BERT inference.")
print("No Kaggle submission.")
