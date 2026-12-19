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
import re
import html
import os
import copy

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "contrastive_encoder_v192"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

SEED = 42
TRAIN_LIMIT = int(os.environ.get("V192_TRAIN_LIMIT", "18000"))
EPOCHS = int(os.environ.get("V192_EPOCHS", "3"))

BATCH = 8
ENCODE_BATCH = 64
SEARCH_BATCH = 32
MAX_LENGTH = 128
REVIEWS = 5
NEGATIVES = 4

LR = 3e-6
TEMPERATURE = 0.05
MARGIN = 0.05
MARGIN_WEIGHT = 0.25
DISTILL_WEIGHT = 0.5
ANCHOR_WEIGHT = 0.5
DISTILL_TEMPERATURE = 0.10


TOP = 500

assert torch.cuda.is_available()

device = torch.device("cuda")
bf16 = torch.cuda.is_bf16_supported()

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

rng = np.random.default_rng(SEED)

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

def read(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def text(x):

    if isinstance(x, dict):
        return " ".join(
            text(v) for v in x.values()
        )

    if isinstance(x, (list, tuple)):
        return " ".join(map(text, x))

    return re.sub(
        r"\s+",
        " ",
        re.sub(
            r"<[^>]+>|\[\[VIDEOID:.*?\]\]",
            " ",
            html.unescape(str(x or ""))
        )
    ).strip()

records = read(ROOT / "data/train_gold.json")
pids = read(O / "product_ids.json")

catalog = {
    str(p["item_id"]): p
    for p in read(ROOT / "data/catalog.json")
}

mined = load(
    O / "multisource_negatives_v190/training_groups.npz"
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

v189 = load(
    O / "sparse_retrieval_v188_v189/results.npz"
)

groups = mined["global_indices"].reshape(-1)
gold = mined["gold"].reshape(-1)

negative_ids = mined["negative_ids"]
negative_sources = mined["negative_sources"]

N = len(groups)
M = len(pids)

assert N == 18000
assert M == 50000
assert negative_ids.shape == (N, 16)
assert negative_sources.shape == negative_ids.shape

assert not (
    negative_ids == gold[:, None]
).any()

assert (
    np.diff(
        np.sort(negative_ids, axis=1),
        axis=1
    ) > 0
).all()

for data in [tune, hold]:

    assert not np.intersect1d(
        groups,
        data["global_indices"]
    ).size

    assert not np.intersect1d(
        gold,
        data["gold"]
    ).size

    for g, y in zip(
        data["global_indices"],
        data["gold"]
    ):

        assert (
            str(records[int(g)]["item_id"])
            == str(pids[int(y)])
        )

for g, y in zip(groups, gold):

    assert (
        str(records[int(g)]["item_id"])
        == str(pids[int(y)])
    )

assert np.array_equal(
    v171["global_indices"].reshape(-1),
    hold["global_indices"].reshape(-1)
)

assert np.array_equal(
    v189["global_indices"].reshape(-1),
    hold["global_indices"].reshape(-1)
)

MODEL_ROOT = (
    O / "retriever_dual_v71"
    / "20261127231946216912"
)

QPATH = MODEL_ROOT / "query_encoder"
PPATH = MODEL_ROOT / "product_encoder"

tokenizer = AutoTokenizer.from_pretrained(
    QPATH,
    local_files_only=True
)

product_tokenizer = AutoTokenizer.from_pretrained(
    PPATH,
    local_files_only=True
)

assert (
    tokenizer.get_vocab()
    == product_tokenizer.get_vocab()
)

qmodel = AutoModel.from_pretrained(
    QPATH,
    local_files_only=True
).to(device)

pmodel = AutoModel.from_pretrained(
    PPATH,
    local_files_only=True
).to(device)

def enable_last_layers(model, count):

    for p in model.parameters():
        p.requires_grad = False

    for layer in model.encoder.layer[-count:]:

        for p in layer.parameters():
            p.requires_grad = True

teacher_q = copy.deepcopy(qmodel).eval()
teacher_p = copy.deepcopy(pmodel).eval()

for teacher in [teacher_q, teacher_p]:
    for param in teacher.parameters():
        param.requires_grad = False

enable_last_layers(qmodel, 2)
enable_last_layers(pmodel, 2)

trainable = [
    p
    for model in [qmodel, pmodel]
    for p in model.parameters()
    if p.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable,
    lr=LR,
    weight_decay=0.01
)

product_texts = []
product_titles = []

for pid in pids:

    row = catalog[str(pid)]

    product_texts.append(
        " ".join(
            text(row.get(k, ""))
            for k in [
                "title",
                "store",
                "features",
                "description"
            ]
        ).strip()
    )

    title = re.sub(
        r"\W+",
        "",
        text(row.get("title", "")).lower()
    )

    product_titles.append(title)

title_codes = {}

title_ids = np.full(
    M, -1, dtype=np.int32
)

for i, title in enumerate(
    product_titles
):

    if len(title) < 8:
        continue

    if title not in title_codes:

        title_codes[title] = len(
            title_codes
        )

    title_ids[i] = title_codes[title]

query_text_cache = {}

def get_reviews(g):

    g = int(g)

    if g not in query_text_cache:

        reviews = [
            text(r.get("text", ""))
            for r in records[g]["reviews"]
            if isinstance(r, dict)
        ]

        reviews = [
            r for r in reviews if r
        ][:REVIEWS]

        query_text_cache[g] = (
            reviews or [""]
        )

    return query_text_cache[g]

def encode(model, texts):

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_special_tokens_mask=True,
        return_tensors="pt"
    )

    special = inputs.pop(
        "special_tokens_mask"
    ).to(device).bool()

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=bf16
    ):

        hidden = model(
            **inputs
        ).last_hidden_state

    hidden = hidden.float()

    mask = (
        inputs["attention_mask"].bool()
        & ~special
    )

    valid = mask.any(
        dim=1, keepdim=True
    )

    mask = torch.where(
        valid,
        mask,
        inputs["attention_mask"].bool()
    )

    weight = mask.unsqueeze(-1).float()

    pooled = (
        (hidden * weight).sum(dim=1)
        / weight.sum(dim=1).clamp_min(1.0)
    )

    return F.normalize(
        pooled,
        dim=-1
    )

def encode_queries(query_groups, encoder=None):

    values = []
    available = []

    for g in query_groups:

        reviews = get_reviews(g)

        available.append(
            [True] * len(reviews)
            + [False] * (
                REVIEWS - len(reviews)
            )
        )

        values.extend(
            reviews
            + [""] * (
                REVIEWS - len(reviews)
            )
        )

    vectors = encode(
        qmodel if encoder is None else encoder,
        values
    ).reshape(
        len(query_groups),
        REVIEWS,
        -1
    )

    available = torch.as_tensor(
        available,
        dtype=torch.bool,
        device=device
    )

    return vectors, available

def pooled_similarity(q, p, available):

    sim = torch.einsum(
        "brh,ph->brp",
        q,
        p
    )

    mask = available.unsqueeze(-1)

    mean = (
        sim.masked_fill(
            ~mask, 0
        ).sum(dim=1)
        / mask.sum(dim=1).clamp_min(1)
    )

    maximum = sim.masked_fill(
        ~mask, -1e4
    ).max(dim=1).values

    return (
        0.5 * mean
        + 0.5 * maximum
    )

def sample_candidates(rows):

    candidates = []

    for i in rows:

        i = int(i)

        y = int(gold[i])

        negatives = negative_ids[i]

        sources = negative_sources[i]

        selected = []

        for source_id in range(4):

            options = negatives[
                sources == source_id
            ]

            if len(options):

                selected.append(
                    int(rng.choice(options))
                )

        remaining = [
            int(p) for p in negatives
            if int(p) not in selected
        ]

        while len(selected) < NEGATIVES:

            j = int(
                rng.integers(len(remaining))
            )

            selected.append(
                remaining.pop(j)
            )

        assert len(selected) == NEGATIVES
        assert y not in selected

        candidates.append(
            [y] + selected
        )

    return np.asarray(
        candidates,
        dtype=np.int32
    )

def training_loss(rows):

    candidates = sample_candidates(rows)

    unique_products, inverse = np.unique(
        candidates.reshape(-1),
        return_inverse=True
    )

    inverse = inverse.reshape(
        len(rows),
        NEGATIVES + 1
    )

    q, available = encode_queries(
        groups[rows]
    )

    p = encode(
        pmodel,
        [
            product_texts[int(i)]
            for i in unique_products
        ]
    )

    scores = pooled_similarity(
        q, p, available
    )

    target = torch.as_tensor(
        inverse[:, 0],
        dtype=torch.long,
        device=device
    )

    same_title = (
        title_ids[gold[rows], None]
        == title_ids[unique_products][None, :]
    )

    same_title &= (
        title_ids[gold[rows], None] >= 0
    )

    same_title[
        np.arange(len(rows)),
        inverse[:, 0]
    ] = False

    ambiguous = torch.as_tensor(
        same_title,
        dtype=torch.bool,
        device=device
    )

    logits = (
        scores / TEMPERATURE
    ).masked_fill(
        ambiguous,
        -1e4
    )

    nce = F.cross_entropy(
        logits,
        target
    )

    own = torch.as_tensor(
        inverse,
        dtype=torch.long,
        device=device
    )

    local_scores = scores.gather(
        1, own
    )

    positive = local_scores[:, :1]
    negatives = local_scores[:, 1:]

    valid_negatives = ~ambiguous.gather(
        1, own[:, 1:]
    )

    penalties = F.relu(
        MARGIN
        + negatives
        - positive
    )

    margin_loss = (
        penalties.masked_fill(
            ~valid_negatives, 0
        ).sum()
        / valid_negatives.sum().clamp_min(1)
    )

    with torch.no_grad():

        teacher_queries, teacher_available = encode_queries(
            groups[rows],
            encoder=teacher_q
        )

        teacher_products = encode(
            teacher_p,
            [
                product_texts[int(i)]
                for i in unique_products
            ]
        )

        teacher_scores = pooled_similarity(
            teacher_queries,
            teacher_products,
            teacher_available
        )

    student_distill_logits = (
        scores / DISTILL_TEMPERATURE
    ).masked_fill(
        ambiguous,
        -1e4
    )

    teacher_distill_logits = (
        teacher_scores / DISTILL_TEMPERATURE
    ).masked_fill(
        ambiguous,
        -1e4
    )

    distill_loss = F.kl_div(
        F.log_softmax(
            student_distill_logits,
            dim=-1
        ),
        F.softmax(
            teacher_distill_logits,
            dim=-1
        ),
        reduction="batchmean"
    )

    query_cosine = (
        q * teacher_queries
    ).sum(dim=-1)

    query_anchor = (
        (1.0 - query_cosine)
        .masked_fill(~available, 0.0)
        .sum()
        / available.sum().clamp_min(1)
    )

    product_anchor = (
        1.0 - (
            p * teacher_products
        ).sum(dim=-1)
    ).mean()

    anchor_loss = (
        0.5 * query_anchor
        + 0.5 * product_anchor
    )

    loss = (
        nce
        + MARGIN_WEIGHT * margin_loss
        + DISTILL_WEIGHT * distill_loss
        + ANCHOR_WEIGHT * anchor_loss
    )

    return (
        loss,
        float(nce.detach().item()),
        float(margin_loss.detach().item()),
        int(ambiguous.sum().item()),
        float(distill_loss.detach().item()),
        float(anchor_loss.detach().item())
    )

@torch.inference_mode()
def build_product_index():

    pmodel.eval()

    vectors = []

    for start in range(
        0, M, ENCODE_BATCH
    ):

        end = min(
            start + ENCODE_BATCH,
            M
        )

        v = encode(
            pmodel,
            product_texts[start:end]
        )

        vectors.append(
            v.cpu().numpy().astype(
                np.float16
            )
        )

        if (
            end % 6400 == 0
            or end == M
        ):

            print(json.dumps({
                "stage": "product_index",
                "completed": end,
                "total": M,
                "elapsed_seconds": round(
                    time.perf_counter() - START,
                    2
                )
            }), flush=True)

    result = np.concatenate(
        vectors,
        axis=0
    )

    assert result.shape[0] == M
    assert np.isfinite(result).all()

    return result

@torch.inference_mode()
def retrieve(data, product_index):

    qmodel.eval()
    pmodel.eval()

    P = F.normalize(
        torch.as_tensor(
            product_index,
            dtype=torch.float32,
            device=device
        ),
        dim=-1
    )

    query_groups = data[
        "global_indices"
    ].reshape(-1)

    all_ids = []
    all_scores = []

    for start in range(
        0,
        len(query_groups),
        SEARCH_BATCH
    ):

        g = query_groups[
            start:start+SEARCH_BATCH
        ]

        q, available = encode_queries(g)

        scores = pooled_similarity(
            q, P, available
        )

        values, indices = torch.topk(
            scores,
            k=TOP,
            dim=1
        )

        all_ids.append(
            indices.cpu().numpy()
            .astype(np.int32)
        )

        all_scores.append(
            values.cpu().numpy()
            .astype(np.float32)
        )

    return (
        np.concatenate(all_ids),
        np.concatenate(all_scores)
    )

def ranks_of(ranked, labels):

    hit = ranked == labels[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

def metrics(ranks):

    return {
        f"R@{k}": float(
            (ranks <= k).mean()
        )
        for k in [
            1, 5, 10, 20,
            50, 100, 300, 500
        ]
    }

def save_checkpoint(epoch):

    path = OUT / "best.pt"
    tmp = OUT / "best.tmp.pt"

    torch.save({
        "epoch": epoch,
        "query": {
            k: v.detach().cpu()
            for k, v in qmodel.state_dict().items()
        },
        "product": {
            k: v.detach().cpu()
            for k, v in pmodel.state_dict().items()
        },
        "max_length": MAX_LENGTH,
        "reviews": REVIEWS,
        "temperature": TEMPERATURE,
        "train_limit": TRAIN_LIMIT
    }, tmp)

    tmp.replace(path)

def load_checkpoint():

    state = torch.load(
        OUT / "best.pt",
        map_location="cpu",
        weights_only=True
    )

    qmodel.load_state_dict(
        state["query"]
    )

    pmodel.load_state_dict(
        state["product"]
    )

    return int(state["epoch"])

def save_index(index):

    tmp = OUT / "best_product_index.tmp.npy"

    np.save(tmp, index)

    tmp.replace(
        OUT / "best_product_index.npy"
    )

train_rows = rng.permutation(
    N
)[:min(TRAIN_LIMIT, N)]

print("===== V192 DATA STATUS =====")

print(json.dumps({
    "available_training_queries": N,
    "selected_training_queries": len(train_rows),
    "products": M,
    "hard_negatives_per_query": NEGATIVES,
    "trainable_parameters": sum(
        p.numel() for p in trainable
    ),
    "epochs": EPOCHS,
    "gpu": torch.cuda.get_device_name(0),
    "bf16": bf16,
    "max_length": MAX_LENGTH,
    "temperature": TEMPERATURE,
    "learning_rate": LR,
    "teacher_distillation": True,
    "distill_weight": DISTILL_WEIGHT,
    "anchor_weight": ANCHOR_WEIGHT,
    "distill_temperature": DISTILL_TEMPERATURE
}, indent=2))

tune_gold = tune[
    "gold"
].reshape(-1)

hold_gold = hold[
    "gold"
].reshape(-1)

torch.cuda.reset_peak_memory_stats()

print("\n===== V192 INITIAL BASELINE =====")

initial_index = build_product_index()

initial_tune_ids, initial_tune_scores = retrieve(
    tune, initial_index
)

initial_tune_ranks = ranks_of(
    initial_tune_ids,
    tune_gold
)

initial_tune_metrics = metrics(
    initial_tune_ranks
)

np.savez_compressed(
    OUT / "initial_tune.npz",
    global_indices=tune["global_indices"],
    gold=tune_gold,
    ranked=initial_tune_ids,
    scores=initial_tune_scores,
    ranks=initial_tune_ranks
)

initial_hold_ids, initial_hold_scores = retrieve(
    hold, initial_index
)

initial_hold_ranks = ranks_of(
    initial_hold_ids,
    hold_gold
)

np.savez_compressed(
    OUT / "initial_holdout.npz",
    global_indices=hold["global_indices"],
    gold=hold_gold,
    ranked=initial_hold_ids,
    scores=initial_hold_scores,
    ranks=initial_hold_ranks
)

print(json.dumps({
    "initial_tune": initial_tune_metrics,
    "initial_holdout": metrics(
        initial_hold_ranks
    )
}, indent=2))

best_epoch = 0

best_metrics = initial_tune_metrics

best_key = (
    best_metrics["R@10"],
    best_metrics["R@100"],
    best_metrics["R@300"]
)

save_checkpoint(0)
save_index(initial_index)

del initial_index

reports = []

for epoch in range(1, EPOCHS + 1):

    qmodel.train()
    pmodel.train()

    order = rng.permutation(train_rows)

    losses = []
    nce_values = []
    margin_values = []
    distill_values = []
    anchor_values = []

    masked_count = 0

    print(
        "\n===== V192 EPOCH",
        epoch,
        "====="
    )

    for start in range(
        0, len(order), BATCH
    ):

        rows = order[
            start:start+BATCH
        ]

        optimizer.zero_grad(
            set_to_none=True
        )

        loss, nce, margin, masked, distill, anchor = (
            training_loss(rows)
        )

        assert torch.isfinite(
            loss
        ).item()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable,
            1.0
        )

        optimizer.step()

        losses.append(
            float(loss.item())
        )

        nce_values.append(nce)
        margin_values.append(margin)
        distill_values.append(distill)
        anchor_values.append(anchor)

        masked_count += masked

        completed = min(
            start + BATCH,
            len(order)
        )

        if (
            completed % 400 == 0
            or completed == len(order)
        ):

            print(json.dumps({
                "stage": "training",
                "epoch": epoch,
                "completed": completed,
                "total": len(order),
                "mean_loss": float(
                    np.mean(losses)
                ),
                "mean_nce": float(
                    np.mean(nce_values)
                ),
                "mean_margin": float(
                    np.mean(margin_values)
                ),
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

    index = build_product_index()

    ranked, scores = retrieve(
        tune, index
    )

    ranks = ranks_of(
        ranked, tune_gold
    )

    report = {
        "epoch": epoch,
        "training_queries": len(train_rows),
        "mean_loss": float(
            np.mean(losses)
        ),
        "mean_nce": float(
            np.mean(nce_values)
        ),
        "mean_margin": float(
            np.mean(margin_values)
        ),
        "mean_distillation": float(
            np.mean(distill_values)
        ),
        "mean_anchor": float(
            np.mean(anchor_values)
        ),
        "masked_ambiguous_pairs": masked_count,
        "tune": metrics(ranks),
        "tune_gain_R10": int(
            (
                (initial_tune_ranks > 10)
                & (ranks <= 10)
            ).sum()
        ),
        "tune_loss_R10": int(
            (
                (initial_tune_ranks <= 10)
                & (ranks > 10)
            ).sum()
        )
    }

    reports.append(report)

    np.savez_compressed(
        OUT / f"tune_epoch{epoch}.npz",
        global_indices=tune["global_indices"],
        gold=tune_gold,
        ranked=ranked,
        scores=scores,
        ranks=ranks
    )

    print("\n===== V192 EPOCH RESULT =====")

    print(json.dumps(
        report,
        indent=2
    ), flush=True)

    current = report["tune"]

    key = (
        current["R@10"],
        current["R@100"],
        current["R@300"]
    )

    safe_recall = (
        current["R@100"]
        >= initial_tune_metrics["R@100"] - 0.005
        and current["R@500"]
        >= initial_tune_metrics["R@500"] - 0.005
    )

    if key > best_key and safe_recall:

        best_epoch = epoch
        best_metrics = current
        best_key = key

        save_checkpoint(epoch)
        save_index(index)

        print(
            "Saved improved contrastive encoder."
        )

    del index

    torch.cuda.empty_cache()

print("\n===== V192 FINAL HOLDOUT =====")

if best_epoch == 0:

    final_ids = initial_hold_ids
    final_scores = initial_hold_scores
    final_ranks = initial_hold_ranks

    print(
        "No improved checkpoint adopted."
    )

else:

    assert load_checkpoint() == best_epoch

    best_index = np.load(
        OUT / "best_product_index.npy",
        allow_pickle=False
    )

    final_ids, final_scores = retrieve(
        hold,
        best_index
    )

    final_ranks = ranks_of(
        final_ids,
        hold_gold
    )

reference = v171["best_ranked"]

baseline_ranks = ranks_of(
    reference,
    hold_gold
)

assert np.isclose(
    (baseline_ranks <= 10).mean(),
    0.740
)

v191 = load(
    O / "contrastive_encoder_v191/results.npz"
)

assert np.array_equal(
    v191["global_indices"].reshape(-1),
    hold["global_indices"].reshape(-1)
)

assert np.array_equal(
    v191["gold"].reshape(-1),
    hold_gold
)

old_oracle = v191[
    "global_oracle"
].reshape(-1)

updated_oracle = np.minimum(
    old_oracle,
    final_ranks
)

summary = {
    "training_queries": len(train_rows),
    "best_epoch": best_epoch,
    "initial_tune": initial_tune_metrics,
    "best_tune": best_metrics,
    "initial_holdout": metrics(
        initial_hold_ranks
    ),
    "final_holdout": metrics(
        final_ranks
    ),
    "holdout_gain_vs_initial_R10": int(
        (
            (initial_hold_ranks > 10)
            & (final_ranks <= 10)
        ).sum()
    ),
    "holdout_loss_vs_initial_R10": int(
        (
            (initial_hold_ranks <= 10)
            & (final_ranks > 10)
        ).sum()
    ),
    "unique_hits_vs_v171_R10": int(
        (
            (baseline_ranks > 10)
            & (final_ranks <= 10)
        ).sum()
    ),
    "previous_global_oracle_R10": float(
        (old_oracle <= 10).mean()
    ),
    "updated_global_oracle_R10": float(
        (updated_oracle <= 10).mean()
    ),
    "new_unique_hits": int(
        (
            (old_oracle > 10)
            & (final_ranks <= 10)
        ).sum()
    ),
    "peak_vram_gb": round(
        torch.cuda.max_memory_allocated()
        / 1024**3,
        3
    ),
    "elapsed_seconds": round(
        time.perf_counter() - START,
        2
    )
}

np.savez_compressed(
    OUT / "results.npz",
    ids=hold["ids"],
    global_indices=hold["global_indices"],
    gold=hold_gold,
    baseline_ranks=baseline_ranks,
    initial_ranked=initial_hold_ids,
    initial_scores=initial_hold_scores,
    initial_ranks=initial_hold_ranks,
    final_ranked=final_ids,
    final_scores=final_scores,
    final_ranks=final_ranks,
    global_oracle=updated_oracle,
    best_epoch=np.asarray(best_epoch)
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "summary": summary,
        "epochs": reports
    }, f, indent=2)

print("\n===== V192 FINAL STATUS =====")

print(json.dumps(
    summary,
    indent=2
))

print("\nSaved:", OUT)
print("Original V71 checkpoints unchanged.")
print("No test inference.")
print("No Kaggle submission.")
