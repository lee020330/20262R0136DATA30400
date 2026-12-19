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
import time
import copy

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "direct_pairwise_ce_v166"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 2
LR = 5e-6
BATCH = 16
REVIEW_BUDGET = 160
PRODUCT_BUDGET = 145
TRAIN_LIMIT = 600

START = time.perf_counter()

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

SOURCE = ROOT / "evaluate_long_context_ce_v159b.py"

assert SOURCE.exists()

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

marker = 'print("\\n===== CONTROL REPRODUCTION =====")'

assert marker in source

ns = {
    "__file__": str(SOURCE),
    "__name__": "__v166__"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(SOURCE),
        "exec"
    ),
    ns
)

model = ns["model"]
tokenizer = ns["tokenizer"]
device = ns["device"]
query_tokens = ns["query_tokens"]
product_tokens = ns["product_tokens"]
make_item = ns["make_item"]
train = ns["train"]
pids = ns["pids"]

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

assert not np.intersect1d(
    tune["global_indices"],
    hold["global_indices"]
).size

assert not np.intersect1d(
    tune["gold"],
    hold["gold"]
).size

def prepare(data, key):

    ids = data["ids"]
    gold = data["gold"].reshape(-1)
    groups = data["global_indices"].reshape(-1)

    assert data["mask"].all()

    for q, y in zip(groups, gold):

        assert (
            train[int(q)]["item_id"]
            == pids[int(y)]
        )

    order = np.argsort(
        -data[key],
        axis=1,
        kind="stable"
    )

    ranked = np.take_along_axis(
        ids, order, axis=1
    )

    hits = ranked == gold[:, None]

    ranks = np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

    return {
        "ranked": ranked,
        "gold": gold,
        "groups": groups,
        "ranks": ranks
    }

tr = prepare(tune, "combined_oof")
va = prepare(hold, "combined_scores")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

train_rows, val_rows = next(
    splitter.split(
        tr["ranked"],
        groups=tr["gold"]
    )
)

train_rows = train_rows[
    tr["ranks"][train_rows] <= 50
]

assert not np.intersect1d(
    tr["gold"][train_rows],
    tr["gold"][val_rows]
).size

rng = np.random.default_rng(SEED)

train_rows = rng.choice(
    train_rows,
    size=min(TRAIN_LIMIT, len(train_rows)),
    replace=False
)

print("===== V166 DATA STATUS =====")
print("Training groups:", len(train_rows))
print("Validation groups:", len(val_rows))
print("Holdout groups:", len(va["gold"]))
print("GPU:", torch.cuda.get_device_name(0))

@lru_cache(maxsize=50000)
def candidate_tokens(pid):

    return product_tokens(
        int(pid),
        PRODUCT_BUDGET,
        False
    )

def pair_items(g, a, b):

    reviews = query_tokens(
        int(g),
        REVIEW_BUDGET
    )[:2]

    pa = candidate_tokens(int(a))
    pb = candidate_tokens(int(b))

    product_pair = (
        pa
        + [tokenizer.sep_token_id]
        + pb
    )

    ab = [
        make_item(q, product_pair)
        for q in reviews
    ]

    reverse_pair = (
        pb
        + [tokenizer.sep_token_id]
        + pa
    )

    ba = [
        make_item(q, reverse_pair)
        for q in reviews
    ]

    return ab + ba, len(reviews)

def forward(items):

    batch = tokenizer.pad(
        items,
        padding=True,
        return_tensors="pt"
    )

    batch = {
        k: v.to(device)
        for k, v in batch.items()
    }

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):

        logits = (
            model(**batch)
            .logits
            .float()
            .flatten()
        )

    return logits

def pair_logit(values, nr):

    ab = values[:nr]
    ba = values[nr:2*nr]

    return (
        ab - ba
    ).mean()

def make_training_plan(epoch):

    local_rng = np.random.default_rng(
        SEED + epoch
    )

    plans = []

    for row in local_rng.permutation(train_rows):

        ranked = tr["ranked"][row]
        positive = int(tr["gold"][row])

        pools = [
            ranked[:10],
            ranked[10:20],
            ranked[20:50]
        ]

        negatives = []

        for pool in pools:

            eligible = [
                int(x) for x in pool
                if int(x) != positive
                and int(x) not in negatives
            ]

            if eligible:

                negatives.append(
                    int(local_rng.choice(eligible))
                )

        for negative in negatives:

            if local_rng.random() < 0.5:

                plans.append((
                    int(tr["groups"][row]),
                    positive,
                    negative,
                    1.0
                ))

            else:

                plans.append((
                    int(tr["groups"][row]),
                    negative,
                    positive,
                    0.0
                ))

    local_rng.shuffle(plans)

    return plans

for parameter in model.parameters():
    parameter.requires_grad = False

for layer in model.bert.encoder.layer[-2:]:

    for parameter in layer.parameters():
        parameter.requires_grad = True

for parameter in model.classifier.parameters():
    parameter.requires_grad = True

params = [
    p for p in model.parameters()
    if p.requires_grad
]

optimizer = torch.optim.AdamW(
    params,
    lr=LR,
    weight_decay=0.01
)

print(
    "Trainable parameters:",
    sum(p.numel() for p in params)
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
            for k in [1, 5, 10, 20, 30, 50, 100]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        )
    }

@torch.inference_mode()
def predict_pairs(data, rows, name):

    model.eval()

    probabilities = np.zeros(
        (len(rows), 10),
        dtype=np.float32
    )

    started = time.perf_counter()

    for i, row in enumerate(rows):

        ranked = data["ranked"][row]
        g = int(data["groups"][row])

        incumbent = int(ranked[9])

        items = []
        slices = []

        for challenger in ranked[10:20]:

            pair, nr = pair_items(
                g,
                int(challenger),
                incumbent
            )

            slices.append((
                len(items),
                nr
            ))

            items.extend(pair)

        values = []

        for start in range(
            0, len(items), BATCH
        ):

            values.append(
                forward(
                    items[start:start+BATCH]
                ).cpu()
            )

        values = torch.cat(values)

        for j, (start, nr) in enumerate(slices):

            delta = pair_logit(
                values[start:start+2*nr],
                nr
            )

            probabilities[i, j] = float(
                torch.sigmoid(delta)
            )

        if (i + 1) % 100 == 0:

            print(json.dumps({
                "mode": name,
                "completed": i + 1,
                "total": len(rows),
                "elapsed_seconds": round(
                    time.perf_counter() - started,
                    2
                )
            }), flush=True)

    assert np.isfinite(
        probabilities
    ).all()

    return probabilities

def promote(data, rows, probabilities, threshold):

    ranked = data["ranked"][rows].copy()
    gold = data["gold"][rows]

    best = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    modified = 0

    for i in range(len(rows)):

        if confidence[i] < threshold:
            continue

        challenger_rank = 10 + int(best[i])

        ranked[i, 9], ranked[i, challenger_rank] = (
            ranked[i, challenger_rank],
            ranked[i, 9]
        )

        modified += 1

    hits = ranked == gold[:, None]

    ranks = np.where(
        hits.any(axis=1),
        hits.argmax(axis=1) + 1,
        100000
    )

    result = metrics(
        ranks,
        data["ranks"][rows]
    )

    result["modified"] = modified
    result["threshold"] = float(threshold)

    return result, ranks, ranked

thresholds = [
    0.55,
    0.65,
    0.75,
    0.85,
    0.90,
    0.95,
    1.01
]

best_epoch = 0
best_threshold = 1.01

best_key = (
    float(
        (tr["ranks"][val_rows] <= 10).mean()
    ),
    0
)

best_state = copy.deepcopy(
    model.state_dict()
)

history = []

print("\n===== V166 VALIDATION BASELINE =====")

print(json.dumps(
    metrics(
        tr["ranks"][val_rows],
        tr["ranks"][val_rows]
    ),
    indent=2
))

initial_probabilities = predict_pairs(
    tr,
    val_rows,
    "validation_initial"
)

for threshold in thresholds:

    result, _, _ = promote(
        tr,
        val_rows,
        initial_probabilities,
        threshold
    )

    print(json.dumps({
        "epoch": 0,
        **result
    }))

    key = (
        result["R@10"],
        -result["modified"]
    )

    if key > best_key:

        best_key = key
        best_threshold = threshold

for epoch in range(1, EPOCHS + 1):

    model.train()

    plans = make_training_plan(epoch)

    losses = []
    correct = 0
    count = 0

    started = time.perf_counter()

    torch.cuda.reset_peak_memory_stats()

    for start in range(
        0, len(plans), 4
    ):

        block = plans[start:start+4]

        items = []
        slices = []
        labels = []

        for g, a, b, label in block:

            pair, nr = pair_items(g, a, b)

            slices.append((
                len(items),
                nr
            ))

            items.extend(pair)
            labels.append(label)

        values = forward(items)

        logits = torch.stack([
            pair_logit(
                values[ix:ix+2*nr],
                nr
            )
            for ix, nr in slices
        ])

        target = torch.as_tensor(
            labels,
            dtype=torch.float32,
            device=device
        )

        loss = F.binary_cross_entropy_with_logits(
            logits,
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

        losses.append(
            float(loss.detach())
        )

        correct += int(
            (
                (logits.detach() >= 0)
                == target.bool()
            ).sum()
        )

        count += len(block)

        if (
            count % 200 == 0
            or count == len(plans)
        ):

            print(json.dumps({
                "epoch": epoch,
                "pairs": count,
                "total": len(plans),
                "mean_loss": float(
                    np.mean(losses)
                ),
                "train_accuracy": correct / count,
                "peak_vram_gb": round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3,
                    3
                ),
                "elapsed_seconds": round(
                    time.perf_counter() - started,
                    2
                )
            }), flush=True)

    probabilities = predict_pairs(
        tr,
        val_rows,
        f"validation_epoch{epoch}"
    )

    np.savez_compressed(
        OUT / f"validation_epoch{epoch}.npz",
        global_indices=tr["groups"][val_rows],
        gold=tr["gold"][val_rows],
        ranked=tr["ranked"][val_rows],
        probabilities=probabilities
    )

    print(
        "\n===== VALIDATION EPOCH",
        epoch,
        "====="
    )

    for threshold in thresholds:

        result, _, _ = promote(
            tr,
            val_rows,
            probabilities,
            threshold
        )

        report = {
            "epoch": epoch,
            **result
        }

        history.append(report)

        print(json.dumps(report))

        key = (
            result["R@10"],
            -result["modified"]
        )

        if key > best_key:

            best_key = key
            best_epoch = epoch
            best_threshold = threshold

            best_state = copy.deepcopy(
                model.state_dict()
            )

model.load_state_dict(best_state)

model.save_pretrained(
    OUT / "best"
)

tokenizer.save_pretrained(
    OUT / "best"
)

print("\n===== V166 SELECTED CONFIG =====")

print(json.dumps({
    "best_epoch": best_epoch,
    "best_threshold": best_threshold,
    "validation_R10": best_key[0]
}, indent=2))

hold_rows = np.arange(
    len(va["gold"])
)

if best_threshold > 1.0:

    probabilities = np.zeros(
        (len(hold_rows), 10),
        dtype=np.float32
    )

    print(
        "No validation improvement."
        " Skipping holdout GPU inference."
    )

else:

    probabilities = predict_pairs(
        va,
        hold_rows,
        "holdout"
    )

result, ranks, ranked = promote(
    va,
    hold_rows,
    probabilities,
    best_threshold
)

print("\n===== V166 HOLDOUT BASELINE =====")

print(json.dumps(
    metrics(
        va["ranks"],
        va["ranks"]
    ),
    indent=2
))

print("\n===== V166 HOLDOUT RESULT =====")

print(json.dumps(
    result,
    indent=2
))

previous_path = (
    O / "residual_dense_v165/results.npz"
)

if not previous_path.exists():

    previous_path = (
        O / "attribute_bm25_v164/results.npz"
    )

previous = load(previous_path)

assert np.array_equal(
    previous["ids"],
    hold["ids"]
)

assert np.array_equal(
    previous["gold"].reshape(-1),
    va["gold"]
)

assert np.array_equal(
    previous["global_indices"].reshape(-1),
    va["groups"]
)

old_oracle = previous["global_oracle"]

new_oracle = np.minimum(
    old_oracle,
    ranks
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
    gold=va["gold"],
    global_indices=va["groups"],
    probabilities=probabilities,
    baseline_ranks=va["ranks"],
    best_ranks=ranks,
    ranked=ranked,
    global_oracle=new_oracle
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "validation_R10": best_key[0],
        "validation_history": history,
        "holdout": result,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter() - START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("Original checkpoint not modified.")
print("Development evaluation only.")
