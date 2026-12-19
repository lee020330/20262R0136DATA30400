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
from transformers import AutoModel, AutoTokenizer
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "boundary_late_interaction_v155"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 3
NEGATIVES = 15
MAX_LENGTH = 160
BATCH = 8
LR = 3e-4
TEMPERATURE = 0.05
FUSION_WEIGHT = 0.25
TOP = 50

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available()

device = torch.device("cuda")

print("===== V155 GPU =====")
print(torch.cuda.get_device_name(0))

def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)

def read_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {key: d[key] for key in d.files}

train = read_json(ROOT / "data/train_gold.json")
catalog = read_json(ROOT / "data/catalog.json")
product_ids = read_json(O / "product_ids.json")

catalog_map = {
    str(row["item_id"]): row
    for row in catalog
}

tune = read_npz(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = read_npz(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

v143 = read_npz(
    O / "discriminative_prf_v143/results.npz"
)

for key in ["ids", "gold", "global_indices"]:
    assert np.array_equal(hold[key], v143[key])

assert not (
    set(tune["global_indices"])
    & set(hold["global_indices"])
)

assert not (
    set(tune["gold"])
    & set(hold["gold"])
)

for d in [tune, hold]:

    assert d["mask"].all()

    for g, y in zip(
        d["global_indices"], d["gold"]
    ):
        assert (
            str(train[int(g)]["item_id"])
            == str(product_ids[int(y)])
        )

def flatten(x):

    if x is None:
        return ""

    if isinstance(x, dict):
        return " ".join(
            flatten(v) for v in x.values()
        )

    if isinstance(x, (list, tuple)):
        return " ".join(
            flatten(v) for v in x
        )

    return str(x)

def product_text(pid):

    row = catalog_map[str(product_ids[int(pid)])]

    return " ".join([
        flatten(row.get("title")),
        flatten(row.get("store")),
        flatten(row.get("features")),
        flatten(row.get("description"))
    ]).strip()

texts = [
    product_text(i)
    for i in range(len(product_ids))
]

MODEL_ROOT = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_ROOT / "query_encoder"),
    local_files_only=True
)

query_encoder = AutoModel.from_pretrained(
    str(MODEL_ROOT / "query_encoder"),
    local_files_only=True
).to(device).eval()

product_encoder = AutoModel.from_pretrained(
    str(MODEL_ROOT / "product_encoder"),
    local_files_only=True
).to(device).eval()

for encoder in [query_encoder, product_encoder]:
    for p in encoder.parameters():
        p.requires_grad_(False)

hidden_size = query_encoder.config.hidden_size

assert (
    hidden_size
    == product_encoder.config.hidden_size
)

class ResidualProjection(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        bottleneck = min(128, hidden)

        self.down = nn.Linear(
            hidden,
            bottleneck,
            bias=False
        )

        self.up = nn.Linear(
            bottleneck,
            hidden,
            bias=False
        )

        nn.init.zeros_(self.up.weight)

    def forward(self, x):

        residual = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + residual,
            dim=-1
        )

projection = ResidualProjection(
    hidden_size
).to(device)

optimizer = torch.optim.AdamW(
    projection.parameters(),
    lr=LR,
    weight_decay=0.01
)

print("Trainable parameters:", sum(
    p.numel()
    for p in projection.parameters()
))

@torch.no_grad()
def encode(model, batch_text):

    batch = tokenizer(
        batch_text,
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

    mask = (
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

    return hidden.float(), mask

def encode_reviews(global_index):

    reviews = [
        str(r.get("text", "") or "")
        for r in train[int(global_index)]["reviews"]
    ]

    reviews = [
        r for r in reviews
        if r.strip()
    ]

    if not reviews:
        reviews = [""]

    return encode(
        query_encoder,
        reviews
    )

def maxsim_score(q, qm, p, pm):

    q = projection(q)
    p = projection(p)

    sim = torch.einsum(
        "rth,bsh->brts",
        q,
        p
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
        / qm.sum(dim=-1)
        .clamp(min=1)[None, :]
    )

    review_valid = qm.any(dim=1)

    mean_score = (
        forward[:, review_valid].mean(dim=1)
        if review_valid.any()
        else forward.mean(dim=1)
    )

    return torch.where(
        pm.any(dim=1),
        mean_score,
        -1.0
    )

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=SEED
)

tr, va = next(
    split.split(
        tune["ids"],
        groups=tune["gold"]
    )
)

assert not (
    set(tune["gold"][tr])
    & set(tune["gold"][va])
)

tune_order = np.argsort(
    -tune["combined_oof"],
    axis=1,
    kind="stable"
)

hold_order = v143["base_order"]


def make_negatives(i, epoch):

    ranked = tune["ids"][i, tune_order[i]]

    positive = int(tune["gold"][i])

    if positive not in ranked:
        return None

    rng = np.random.default_rng(
        SEED + i + epoch * 100000
    )

    def sample_band(start, end, count):

        pool = [
            int(pid)
            for pid in ranked[start:end]
            if int(pid) != positive
        ]

        pool = list(dict.fromkeys(pool))

        if not pool:
            return []

        return rng.choice(
            pool,
            size=min(count, len(pool)),
            replace=False
        ).tolist()

    hard = sample_band(0, 5, 4)
    boundary = sample_band(5, 16, 6)
    middle = sample_band(16, 40, 3)
    tail = sample_band(40, 100, 2)

    chosen = list(dict.fromkeys(
        hard + boundary + middle + tail
    ))

    remaining = [
        int(pid)
        for pid in ranked
        if int(pid) != positive
        and int(pid) not in chosen
    ]

    if len(chosen) < NEGATIVES:

        needed = NEGATIVES - len(chosen)

        chosen.extend(
            rng.choice(
                remaining,
                size=min(
                    needed,
                    len(remaining)
                ),
                replace=False
            ).tolist()
        )

    chosen = chosen[:NEGATIVES]

    assert len(chosen) == NEGATIVES
    assert positive not in chosen
    assert len(set(chosen)) == NEGATIVES

    return [positive] + chosen

def zscore(x):

    return (
        x - x.mean()
    ) / (
        x.std() + 1e-8
    )

def rank_of(ranked, gold):

    hit = np.flatnonzero(
        ranked == gold
    )

    return int(hit[0] + 1) if len(hit) else 100000

@torch.no_grad()
def evaluate(d, rows, order, name):

    projection.eval()

    ranks = []
    baseline_ranks = []
    all_scores = []
    all_candidates = []

    start = time.perf_counter()

    for i in rows:

        g = d["global_indices"][i]
        gold = d["gold"][i]

        reference = d["ids"][i, order[i]]
        candidate = reference[:TOP]

        q, qm = encode_reviews(g)

        scores = []

        for begin in range(0, TOP, BATCH):

            batch_ids = candidate[
                begin:begin + BATCH
            ]

            p, pm = encode(
                product_encoder,
                [texts[int(pid)] for pid in batch_ids]
            )

            score = maxsim_score(
                q, qm, p, pm
            )

            scores.extend(
                score.cpu().tolist()
            )

        scores = np.asarray(
            scores,
            dtype=np.float32
        )

        position = zscore(
            -np.log1p(
                np.arange(len(candidate))
            )
        )

        mixed = (
            position
            + FUSION_WEIGHT * zscore(scores)
        )

        tail = np.argsort(
            -mixed[5:],
            kind="stable"
        ) + 5

        local_order = np.concatenate([
            np.arange(5),
            tail
        ])

        ranked = np.concatenate([
            candidate[local_order],
            reference[TOP:]
        ])

        ranks.append(
            rank_of(ranked, gold)
        )

        baseline_ranks.append(
            rank_of(reference, gold)
        )

        all_scores.append(scores)
        all_candidates.append(candidate)

    ranks = np.asarray(ranks)
    baseline_ranks = np.asarray(baseline_ranks)

    gain = (
        (baseline_ranks > 10)
        & (ranks <= 10)
    )

    loss = (
        (baseline_ranks <= 10)
        & (ranks > 10)
    )

    result = {
        "name": name,
        "queries": len(rows),
        "baseline_R10": float(
            (baseline_ranks <= 10).mean()
        ),
        **{
            f"R@{k}": float(
                (ranks <= k).mean()
            )
            for k in [1, 5, 10, 20, 50]
        },
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum() - loss.sum()
        ),
        "elapsed_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    print(json.dumps(result))

    np.savez_compressed(
        OUT / f"{name}.npz",
        candidates=np.asarray(all_candidates),
        scores=np.asarray(all_scores),
        gold=d["gold"][rows],
        global_indices=d["global_indices"][rows],
        ranks=ranks,
        baseline_ranks=baseline_ranks
    )

    return result

print("\n===== V155 SPLIT =====")
print("Training queries:", len(tr))
print("Validation queries:", len(va))
print("Shared gold products:", 0)

print("\n===== BEFORE TRAINING =====")

initial = evaluate(
    tune,
    va,
    tune_order,
    "validation_initial"
)

history = [initial]

best_r10 = initial["R@10"]
best_epoch = 0

torch.save(
    projection.state_dict(),
    OUT / "best_projection.pt"
)

torch.cuda.reset_peak_memory_stats()

for epoch in range(1, EPOCHS + 1):

    projection.train()

    rng = np.random.default_rng(
        SEED + epoch
    )

    shuffled = rng.permutation(tr)

    losses = []
    correct = 0
    processed = 0

    start = time.perf_counter()

    for i in shuffled:

        candidates = make_negatives(
            int(i),
            epoch
        )

        if candidates is None:
            continue

        q, qm = encode_reviews(
            tune["global_indices"][i]
        )

        p, pm = encode(
            product_encoder,
            [
                texts[pid]
                for pid in candidates
            ]
        )

        scores = maxsim_score(
            q, qm, p, pm
        )

        logits = (
            scores[None, :]
            / TEMPERATURE
        )

        target = torch.zeros(
            1,
            dtype=torch.long,
            device=device
        )

        listwise_loss = F.cross_entropy(
            logits,
            target
        )

        pairwise_loss = F.softplus(
            (scores[1:] - scores[0])
            / TEMPERATURE
        ).mean()

        loss = (
            listwise_loss
            + 0.25 * pairwise_loss
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            projection.parameters(),
            1.0
        )

        optimizer.step()

        losses.append(
            float(loss.detach().item())
        )

        correct += int(
            scores.argmax().item() == 0
        )

        processed += 1

        if processed % 100 == 0:

            print(json.dumps({
                "epoch": epoch,
                "processed": processed,
                "mean_loss": float(
                    np.mean(losses)
                ),
                "train_top1": correct / processed,
                "elapsed_seconds": round(
                    time.perf_counter() - start,
                    2
                )
            }))

    if processed == 0:
        raise RuntimeError(
            "No eligible training groups"
        )

    print("\n===== EPOCH TRAINING =====")

    print(json.dumps({
        "epoch": epoch,
        "groups": processed,
        "mean_loss": float(
            np.mean(losses)
        ),
        "train_top1": correct / processed,
        "peak_vram_gb": (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )
    }))

    print("\n===== EPOCH VALIDATION =====")

    result = evaluate(
        tune,
        va,
        tune_order,
        f"validation_epoch{epoch}"
    )

    history.append(result)

    torch.save(
        projection.state_dict(),
        OUT / f"projection_epoch{epoch}.pt"
    )

    if result["R@10"] > best_r10:

        best_r10 = result["R@10"]
        best_epoch = epoch

        torch.save(
            projection.state_dict(),
            OUT / "best_projection.pt"
        )

print("\n===== BEST VALIDATION CHECKPOINT =====")

print(json.dumps({
    "best_epoch": best_epoch,
    "best_R10": best_r10,
    "initial_R10": initial["R@10"]
}))

print("\n===== HOLDOUT INITIAL VS TRAINED =====")

with torch.no_grad():
    projection.up.weight.zero_()

hold_initial = evaluate(
    hold,
    np.arange(len(hold["ids"])),
    hold_order,
    "holdout_initial"
)

projection.load_state_dict(
    torch.load(
        OUT / "best_projection.pt",
        map_location=device,
        weights_only=True
    )
)

hold_trained = evaluate(
    hold,
    np.arange(len(hold["ids"])),
    hold_order,
    "holdout_trained"
)

previous = read_npz(
    O / "residual_late_interaction_v154/results.npz"
)

assert np.array_equal(
    hold["global_indices"],
    previous["global_indices"]
)

assert np.array_equal(
    hold["gold"],
    previous["gold"]
)

trained = read_npz(
    OUT / "holdout_trained.npz"
)

untrained = read_npz(
    OUT / "holdout_initial.npz"
)

old_oracle = previous["global_oracle"]

new_oracle = np.minimum(
    old_oracle,
    np.minimum(
        trained["ranks"],
        untrained["ranks"]
    )
)

oracle_result = {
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
    oracle_result,
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    gold=hold["gold"],
    global_indices=hold["global_indices"],
    trained_ranks=trained["ranks"],
    initial_ranks=untrained["ranks"],
    global_oracle=new_oracle
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "best_epoch": best_epoch,
        "validation_history": history,
        "holdout_initial": hold_initial,
        "holdout_trained": hold_trained,
        "global_oracle": oracle_result
    }, f, indent=2)

print("\nSaved:", OUT)
print("Projection training completed.")
print("Development evaluation only.")
