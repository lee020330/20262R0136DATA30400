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
from functools import lru_cache
import json
import copy
import re
import html
import time

import numpy as np
import torch
import torch.nn.functional as F
import lightgbm as lgb

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "discriminative_ce_v174"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_LIMIT = 3000
VAL_LIMIT = 200
EPOCHS = 2
GROUP_BATCH = 4
INFER_BATCH = 32
LR = 5e-6
TOP = 50
ALPHA = 0.25

START = time.perf_counter()

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available()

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

train = read(ROOT / "data/train_gold.json")

pids = read(O / "product_ids.json")

catalog = {
    p["item_id"]: p
    for p in read(ROOT / "data/catalog.json")
}

training = load(
    O / "large_scale_lexical_v172/training_features.npz"
)

dense_products = load(
    O / "large_scale_dense_v173/full_product_embeddings.npz"
)

dense_queries = load(
    O / "large_scale_dense_v173/all_query_embeddings.npz"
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

v173 = load(
    O / "large_scale_dense_v173/results.npz"
)

groups = training["groups"].reshape(-1)

assert (training["sizes"] == 32).all()

train_candidates = training[
    "candidate_ids"
].reshape(-1, 32)

train_labels = training[
    "labels"
].reshape(-1, 32)

assert (train_labels.sum(axis=1) == 1).all()

targets = train_labels.argmax(axis=1)

train_gold = train_candidates[
    np.arange(len(groups)),
    targets
]

for g, y in zip(groups, train_gold):

    assert (
        train[int(g)]["item_id"]
        == pids[int(y)]
    )

for d in [tune, hold]:

    assert not np.intersect1d(
        groups, d["global_indices"]
    ).size

    assert not np.intersect1d(
        train_gold, d["gold"]
    ).size

    assert d["mask"].all()

for d in [v171, v173]:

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

assert np.array_equal(
    dense_products["product_ids"],
    np.arange(len(pids))
)

query_lookup = {
    int(g): i
    for i, g in enumerate(
        dense_queries["groups"]
    )
}

rng = np.random.default_rng(SEED)

selected_train = rng.permutation(
    len(groups)
)[:TRAIN_LIMIT]

selected_val = np.sort(
    rng.choice(
        len(tune["gold"]),
        size=VAL_LIMIT,
        replace=False
    )
)

print("===== V174 DATA STATUS =====")

print(json.dumps({
    "training_groups": len(selected_train),
    "validation_groups": len(selected_val),
    "holdout_groups": len(hold["gold"]),
    "gpu": torch.cuda.get_device_name(0)
}, indent=2))

lexical_model = lgb.Booster(
    model_file=str(
        O / "large_scale_lexical_v172/train_18000.txt"
    )
)

lexical_features = training["features"].reshape(
    len(groups), 32, -1
)

lexical_scores = lexical_model.predict(
    lexical_features[selected_train].reshape(
        -1, lexical_features.shape[-1]
    )
).reshape(len(selected_train), 32)

def normalize(x):

    return x / np.linalg.norm(
        x,
        axis=-1,
        keepdims=True
    ).clip(min=1e-8)

dense_scores = np.zeros_like(
    lexical_scores
)

for j, row in enumerate(selected_train):

    qi = query_lookup[int(groups[row])]

    q = dense_queries["vectors"][
        qi,
        dense_queries["available"][qi]
    ].astype(np.float32)

    p = dense_products["vectors"][
        train_candidates[row]
    ].astype(np.float32)

    q = normalize(q)
    p = normalize(p)

    s = p @ q.T

    dense_scores[j] = (
        0.5 * s.mean(axis=1)
        + 0.5 * s.max(axis=1)
    )

assert np.isfinite(dense_scores).all()
assert np.isfinite(lexical_scores).all()

def negative_plan(epoch):

    local_rng = np.random.default_rng(
        SEED + epoch
    )

    result = []

    for j in local_rng.permutation(
        len(selected_train)
    ):

        row = selected_train[j]
        positive_col = int(targets[row])

        chosen = {positive_col}
        negatives = []

        for score in [
            dense_scores[j],
            lexical_scores[j]
        ]:

            order = np.argsort(
                -score, kind="stable"
            )

            for col in order:

                col = int(col)

                if col not in chosen:

                    negatives.append(col)
                    chosen.add(col)
                    break

        remaining = [
            c for c in range(32)
            if c not in chosen
        ]

        third = int(
            local_rng.choice(remaining)
        )

        negatives.append(third)

        cols = np.asarray([
            positive_col,
            *negatives
        ])

        local_rng.shuffle(cols)

        candidate_ids = train_candidates[
            row, cols
        ]

        target = int(
            np.flatnonzero(
                cols == positive_col
            )[0]
        )

        result.append((
            int(groups[row]),
            candidate_ids,
            target
        ))

    return result

MODEL_PATH = O / "reviewwise_v25/best"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        MODEL_PATH,
        num_labels=1,
        local_files_only=True
    )
    .cuda()
)

for p in model.parameters():
    p.requires_grad = False

for layer in model.bert.encoder.layer[-2:]:

    for p in layer.parameters():
        p.requires_grad = True

for p in model.classifier.parameters():
    p.requires_grad = True

params = [
    p for p in model.parameters()
    if p.requires_grad
]

print("Trainable parameters:", sum(
    p.numel() for p in params
))

optimizer = torch.optim.AdamW(
    params,
    lr=LR,
    weight_decay=0.01
)

def enc(value, budget):

    return tokenizer.encode(
        value,
        add_special_tokens=False,
        truncation=True,
        max_length=budget
    )

@lru_cache(maxsize=20000)
def query_tokens(g):

    rr = [
        text(r.get("text", ""))
        for r in train[int(g)]["reviews"]
        if isinstance(r, dict)
    ]

    rr = [
        r for r in rr if r
    ][:5] or [""]

    return [
        enc(r, 160)
        for r in rr
    ]

@lru_cache(maxsize=50000)
def product_tokens(pid):

    p = catalog[pids[int(pid)]]

    title = enc(
        text(p.get("title")),
        64
    )

    rest = enc(
        " ".join(
            text(p.get(k))
            for k in [
                "store",
                "features",
                "description"
            ]
        ),
        125 - len(title)
    )

    return (
        title
        + [tokenizer.sep_token_id]
        + rest
    )

def make_item(q, p):

    x = tokenizer.build_inputs_with_special_tokens(
        q, p
    )

    return {
        "input_ids": x,
        "attention_mask": [1] * len(x),
        "token_type_ids": (
            tokenizer.create_token_type_ids_from_sequences(
                q, p
            )
        )
    }

def forward(items):

    batch = tokenizer.pad(
        items,
        padding=True,
        return_tensors="pt"
    )

    batch = {
        k: v.cuda()
        for k, v in batch.items()
    }

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):

        return (
            model(**batch)
            .logits.float()
            .flatten()
        )

def aggregate(values):

    return (
        0.5 * values.mean(dim=-1)
        + 0.5 * values.max(dim=-1).values
    )

@torch.inference_mode()
def score_candidates(g, candidate_ids):

    rr = query_tokens(int(g))
    nr = len(rr)

    result = []

    chunk = max(
        1, INFER_BATCH // nr
    )

    for start in range(
        0, len(candidate_ids), chunk
    ):

        cc = candidate_ids[
            start:start+chunk
        ]

        items = [
            make_item(
                q,
                product_tokens(int(pid))
            )
            for pid in cc
            for q in rr
        ]

        values = forward(items).reshape(
            len(cc), nr
        )

        result.append(
            aggregate(values)
            .cpu().numpy()
        )

    return np.concatenate(result)

def prepare(data, rows, key):

    rows = np.asarray(rows)

    ids = data["ids"][rows]

    order = np.argsort(
        -data[key][rows],
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    candidates = ranked[:, :TOP]

    ce = np.take_along_axis(
        data["ce"][rows],
        order[:, :TOP],
        axis=1
    )

    combined = np.take_along_axis(
        data[key][rows],
        order[:, :TOP],
        axis=1
    )

    return {
        "groups": data["global_indices"][rows],
        "gold": data["gold"][rows].reshape(-1),
        "candidates": candidates,
        "ranked": ranked,
        "ce": ce,
        "combined": combined
    }

val = prepare(
    tune,
    selected_val,
    "combined_oof"
)

holdout = prepare(
    hold,
    np.arange(len(hold["gold"])),
    "combined_scores"
)

model.eval()

errors = []

for i in range(5):

    replay = score_candidates(
        val["groups"][i],
        val["candidates"][i, :10]
    )

    errors.extend(
        np.abs(
            replay - val["ce"][i, :10]
        )
    )

errors = np.asarray(errors)

print("\n===== V174 CONTROL REPLAY =====")

print(json.dumps({
    "pairs": len(errors),
    "mae": float(errors.mean()),
    "max_error": float(errors.max())
}))

assert errors.max() < 0.02

def zscore(x):

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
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
                1, 5, 10, 20, 30, 50, 100
            ]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

def rank_scores(data, scores, protect=0):

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (len(scores), protect)
    )

    tail = np.argsort(
        -scores[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    order = np.concatenate([
        prefix, tail
    ], axis=1)

    return np.concatenate([
        np.take_along_axis(
            data["candidates"],
            order,
            axis=1
        ),
        data["ranked"][:, TOP:]
    ], axis=1)

def evaluate(data, scores):

    baseline = ranks_of(
        data["ranked"],
        data["gold"]
    )

    direct = ranks_of(
        rank_scores(data, scores),
        data["gold"]
    )

    normal_fusion = (
        0.75 * zscore(data["combined"])
        + 0.25 * zscore(scores)
    )

    fused = ranks_of(
        rank_scores(
            data,
            normal_fusion,
            protect=5
        ),
        data["gold"]
    )

    delta = (
        scores - data["ce"]
    ) / (
        data["ce"].std(
            axis=1,
            keepdims=True
        ) + 1e-8
    )

    residual_score = (
        zscore(data["combined"])
        + ALPHA * delta
    )

    residual_ranked = rank_scores(
        data,
        residual_score,
        protect=5
    )

    residual = ranks_of(
        residual_ranked,
        data["gold"]
    )

    return {
        "baseline": metrics(
            baseline, baseline
        ),
        "direct": metrics(
            direct, baseline
        ),
        "fused": metrics(
            fused, baseline
        ),
        "residual": metrics(
            residual, baseline
        )
    }, direct, fused, residual, residual_ranked

@torch.inference_mode()
def predict(data, name):

    model.eval()

    scores = np.zeros_like(
        data["ce"],
        dtype=np.float32
    )

    for i, g in enumerate(data["groups"]):

        scores[i] = score_candidates(
            g,
            data["candidates"][i]
        )

        if (
            (i + 1) % 50 == 0
            or i + 1 == len(scores)
        ):

            print(json.dumps({
                "stage": name,
                "completed": i + 1,
                "total": len(scores),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

    assert np.isfinite(scores).all()

    return scores

initial_result, _, _, _, _ = evaluate(
    val, val["ce"]
)

print("\n===== V174 INITIAL VALIDATION =====")

print(json.dumps(
    initial_result,
    indent=2
))

best_epoch = 0

best_key = (
    initial_result["residual"]["R@10"],
    initial_result["fused"]["R@10"]
)

best_state = {
    k: v.detach().cpu().clone()
    for k, v in model.state_dict().items()
}

history = []

for epoch in range(1, EPOCHS + 1):

    model.train()

    plans = negative_plan(epoch)

    epoch_rng = np.random.default_rng(
        SEED + epoch
    )

    losses = []
    correct = 0
    count = 0

    torch.cuda.reset_peak_memory_stats()

    print("\n===== V174 TRAINING EPOCH", epoch, "=====")

    for start in range(
        0, len(plans), GROUP_BATCH
    ):

        block = plans[
            start:start+GROUP_BATCH
        ]

        items = []
        target = []

        for g, candidate_ids, label in block:

            rr = query_tokens(g)

            selected = epoch_rng.choice(
                len(rr),
                size=2,
                replace=len(rr) < 2
            )

            rr = [
                rr[int(j)]
                for j in selected
            ]

            for pid in candidate_ids:

                p = product_tokens(
                    int(pid)
                )

                for q in rr:

                    items.append(
                        make_item(q, p)
                    )

            target.append(label)

        values = forward(items).reshape(
            len(block), 4, 2
        )

        scores = aggregate(values)

        target = torch.as_tensor(
            target,
            dtype=torch.long,
            device="cuda"
        )

        loss = F.cross_entropy(
            scores,
            target
        )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            params,
            1.0
        )

        optimizer.step()

        correct += int(
            (
                scores.argmax(dim=1)
                == target
            ).sum()
        )

        count += len(block)

        losses.append(
            float(loss.detach())
        )

        if (
            count % 200 == 0
            or count == len(plans)
        ):

            print(json.dumps({
                "epoch": epoch,
                "completed": count,
                "total": len(plans),
                "mean_loss": float(
                    np.mean(losses)
                ),
                "train_top1": correct / count,
                "peak_vram_gb": round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3,
                    3
                ),
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

    scores = predict(
        val,
        f"validation_epoch{epoch}"
    )

    result, direct, fused, residual, ranked = (
        evaluate(val, scores)
    )

    report = {
        "epoch": epoch,
        **result
    }

    history.append(report)

    print("\n===== V174 VALIDATION =====")

    print(json.dumps(
        report,
        indent=2
    ))

    np.savez_compressed(
        OUT / f"validation_epoch{epoch}.npz",
        global_indices=val["groups"],
        candidates=val["candidates"],
        gold=val["gold"],
        scores=scores,
        direct_ranks=direct,
        fused_ranks=fused,
        residual_ranks=residual
    )

    key = (
        result["residual"]["R@10"],
        result["fused"]["R@10"]
    )

    if key > best_key:

        best_key = key
        best_epoch = epoch

        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    model.save_pretrained(
        OUT / f"epoch_{epoch}"
    )

model.load_state_dict(best_state)

model.save_pretrained(
    OUT / "best"
)

tokenizer.save_pretrained(
    OUT / "best"
)

print("\n===== V174 SELECTED EPOCH =====")

print(json.dumps({
    "best_epoch": best_epoch,
    "validation_residual_R10": best_key[0],
    "validation_fused_R10": best_key[1]
}, indent=2))

if best_epoch == 0:

    print(
        "No validation improvement."
        " Skipping additional holdout GPU inference."
    )

    hold_scores = holdout["ce"].copy()

else:

    hold_scores = predict(
        holdout,
        "holdout"
    )

result, direct, fused, residual, ranked = (
    evaluate(holdout, hold_scores)
)

print("\n===== V174 HOLDOUT COMPARISON =====")

print(json.dumps(
    result,
    indent=2
))

reference = v171["best_ranked"]

reference_ranks = ranks_of(
    reference,
    holdout["gold"]
)

assert np.isclose(
    (reference_ranks <= 10).mean(),
    0.740
)

final_ranked = reference.copy()

if best_epoch > 0:

    for i in range(len(reference)):

        delta = (
            hold_scores[i]
            - holdout["ce"][i]
        ) / (
            holdout["ce"][i].std()
            + 1e-8
        )

        score_lookup = {
            int(pid): float(value)
            for pid, value in zip(
                holdout["candidates"][i],
                delta
            )
        }

        positions = [
            j
            for j, pid in enumerate(reference[i])
            if j >= 5
            and int(pid) in score_lookup
        ]

        if not positions:
            continue

        product_ids = reference[i, positions]

        base_score = -np.log(
            np.asarray(positions) + 1
        )

        base_score = (
            base_score - base_score.mean()
        ) / (
            base_score.std() + 1e-8
        )

        correction = np.asarray([
            score_lookup[int(pid)]
            for pid in product_ids
        ])

        score = (
            base_score
            + 0.10 * correction
        )

        order = np.argsort(
            -score,
            kind="stable"
        )

        final_ranked[
            i, positions
        ] = product_ids[order]

final_ranks = ranks_of(
    final_ranked,
    holdout["gold"]
)

final_result = metrics(
    final_ranks,
    reference_ranks
)

print("\n===== V174 V171 RESIDUAL RESULT =====")

print(json.dumps(
    final_result,
    indent=2
))

old_oracle = v173["global_oracle"]

oracle = np.min(
    np.stack([
        direct,
        fused,
        residual,
        final_ranks,
        reference_ranks
    ]),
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

print("\n===== UPDATED GLOBAL ORACLE =====")

print(json.dumps(
    oracle_summary,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=holdout["gold"],
    global_indices=holdout["groups"],
    candidates=holdout["candidates"],
    original_ce=holdout["ce"],
    trained_ce=hold_scores,
    direct_ranks=direct,
    fused_ranks=fused,
    residual_ranks=residual,
    final_ranks=final_ranks,
    final_ranked=final_ranked,
    baseline_ranks=reference_ranks,
    global_oracle=new_oracle,
    best_epoch=np.asarray(best_epoch)
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "best_epoch": best_epoch,
        "initial_validation": initial_result,
        "validation_history": history,
        "holdout": result,
        "v171_residual": final_result,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Original CE checkpoint not modified.")
print("Development evaluation only.")
