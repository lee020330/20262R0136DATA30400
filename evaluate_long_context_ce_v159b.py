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
import re
import html
import time
import os
from functools import lru_cache

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "long_context_ce_v159b"
OUT.mkdir(parents=True, exist_ok=True)

PILOT_QUERIES = 100
TOP = 50
BATCH = 16
SEED = 42

def load(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}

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

d = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

train = read(ROOT / "data/train_gold.json")

catalog = {
    p["item_id"]: p
    for p in read(ROOT / "data/catalog.json")
}

pids = read(O / "product_ids.json")

assert d["mask"].all()

ids = d["ids"]
gold = d["gold"].reshape(-1)
groups = d["global_indices"]

ce = d["ce"].astype(np.float32)
combined = d["combined_oof"].astype(np.float32)
retrieval = d["retrieval"].astype(np.float32)

assert np.isfinite(ce).all()
assert np.isfinite(combined).all()
assert np.isfinite(retrieval).all()

for g, y in zip(groups, gold):
    assert train[int(g)]["item_id"] == pids[int(y)]

rng = np.random.default_rng(SEED)

selected = np.sort(
    rng.choice(
        len(ids),
        size=PILOT_QUERIES,
        replace=False
    )
)

ids = ids[selected]
gold = gold[selected]
groups = groups[selected]

ce = ce[selected]
combined = combined[selected]
retrieval = retrieval[selected]

base_order = np.argsort(
    -combined,
    axis=1,
    kind="stable"
)

top_idx = base_order[:, :TOP]

candidates = np.take_along_axis(
    ids, top_idx, axis=1
)

old_ce = np.take_along_axis(
    ce, top_idx, axis=1
)

old_combined = np.take_along_axis(
    combined, top_idx, axis=1
)

old_retrieval = np.take_along_axis(
    retrieval, top_idx, axis=1
)

reference_ids = np.take_along_axis(
    ids, base_order, axis=1
)

assert torch.cuda.is_available()

device = torch.device("cuda")

modelpath = O / "reviewwise_v25/best"

tokenizer = AutoTokenizer.from_pretrained(
    str(modelpath),
    local_files_only=True
)

model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        str(modelpath),
        num_labels=1,
        local_files_only=True
    )
    .to(device)
    .eval()
)

max_positions = int(
    model.config.max_position_embeddings
)

print("===== V159B GPU =====")
print(torch.cuda.get_device_name(0))
print("Model max positions:", max_positions)

configs = {
    "control": {
        "review": 160,
        "product": 125,
        "balanced": False
    },
    "medium": {
        "review": 160,
        "product": 192,
        "balanced": False
    },
    "long": {
        "review": 160,
        "product": 288,
        "balanced": False
    },
    "field_balanced": {
        "review": 160,
        "product": 288,
        "balanced": True
    },
    "product_focused": {
        "review": 112,
        "product": 288,
        "balanced": False
    }
}

def enc(value, n):
    if n <= 0:
        return []

    return tokenizer.encode(
        value,
        add_special_tokens=False,
        truncation=True,
        max_length=n
    )

@lru_cache(maxsize=20000)
def query_tokens(global_index, budget):

    row = train[int(global_index)]

    values = [
        text(r.get("text", ""))
        for r in row["reviews"]
        if isinstance(r, dict)
    ]

    values = [
        v for v in values if v
    ][:5] or [""]

    return [
        enc(v, budget)
        for v in values
    ]

@lru_cache(maxsize=50000)
def product_tokens(pid, budget, balanced):

    row = catalog[pids[int(pid)]]

    if not balanced:

        title = enc(
            text(row.get("title")),
            64
        )

        rest = enc(
            " ".join(
                text(row.get(k))
                for k in (
                    "store",
                    "features",
                    "description"
                )
            ),
            budget - len(title)
        )

        return (
            title
            + [tokenizer.sep_token_id]
            + rest
        )

    field_caps = [
        ("title", 64),
        ("store", 16),
        ("features", 96),
        ("description", 112)
    ]

    parts = []

    for field, cap in field_caps:

        value = enc(
            text(row.get(field)),
            cap
        )

        if value:
            parts.append(value)

    result = []

    for part in parts:

        if result:
            result.append(
                tokenizer.sep_token_id
            )

        result.extend(part)

    assert len(result) <= budget + 3

    return result

def make_item(q, p):

    x = tokenizer.build_inputs_with_special_tokens(
        q, p
    )

    assert len(x) <= max_positions

    return {
        "input_ids": x,
        "attention_mask": [1] * len(x),
        "token_type_ids":
            tokenizer.create_token_type_ids_from_sequences(
                q, p
            )
    }

@torch.inference_mode()
def score_query(global_index, candidate_ids, config):

    rr = query_tokens(
        int(global_index),
        config["review"]
    )

    nreviews = len(rr)

    items = []

    for pid in candidate_ids:

        p = product_tokens(
            int(pid),
            config["product"],
            config["balanced"]
        )

        for q in rr:
            items.append(make_item(q, p))

    result = []

    for start in range(0, len(items), BATCH):

        batch = tokenizer.pad(
            items[start:start + BATCH],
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

        result.extend(
            logits.cpu().tolist()
        )

    logits = np.asarray(
        result,
        dtype=np.float32
    ).reshape(
        len(candidate_ids),
        nreviews
    )

    assert np.isfinite(logits).all()

    aggregate = (
        0.5 * logits.mean(axis=1)
        + 0.5 * logits.max(axis=1)
    )

    padded = np.full(
        (len(candidate_ids), 5),
        np.nan,
        dtype=np.float32
    )

    padded[:, :nreviews] = logits

    return aggregate, padded, nreviews

print("\n===== CONTROL REPRODUCTION =====")

check_rows = np.arange(
    min(8, PILOT_QUERIES)
)

errors = []

for i in check_rows:

    score, _, _ = score_query(
        groups[i],
        candidates[i],
        configs["control"]
    )

    errors.extend(
        np.abs(score - old_ce[i]).tolist()
    )

errors = np.asarray(errors)

print(json.dumps({
    "pairs": len(errors),
    "mean_absolute_error": float(errors.mean()),
    "max_absolute_error": float(errors.max()),
    "within_0.05": float(
        (errors <= 0.05).mean()
    )
}, indent=2))

if (errors <= 0.05).mean() < 0.95:

    raise RuntimeError(
        "Original CE reproduction failed."
    )

def checkpoint(
    path,
    scores,
    logits,
    counts,
    done,
    config
):

    temp = path.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp,
        candidates=candidates,
        gold=gold,
        global_indices=groups,
        selected=selected,
        scores=scores,
        review_logits=logits,
        review_counts=counts,
        done=done,
        config_json=np.asarray(
            json.dumps(config, sort_keys=True)
        )
    )

    os.replace(temp, path)

score_bank = {
    "control": old_ce.copy()
}

for name, config in configs.items():

    if name == "control":
        continue

    path = OUT / f"{name}.npz"

    scores = np.full(
        candidates.shape,
        np.nan,
        dtype=np.float32
    )

    review_logits = np.full(
        (*candidates.shape, 5),
        np.nan,
        dtype=np.float32
    )

    counts = np.zeros(
        PILOT_QUERIES,
        dtype=np.int32
    )

    done = np.zeros(
        PILOT_QUERIES,
        dtype=bool
    )

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["global_indices"], groups
        )

        assert np.array_equal(
            cache["candidates"], candidates
        )

        assert np.array_equal(
            cache["gold"], gold
        )

        assert json.loads(
            str(cache["config_json"].item())
        ) == config

        scores = cache["scores"]
        review_logits = cache["review_logits"]
        counts = cache["review_counts"]
        done = cache["done"]

    pending = np.flatnonzero(~done)

    print("\n===== SCORING:", name, "=====")
    print("Cached queries:", int(done.sum()))
    print("Pending queries:", len(pending))

    start = time.perf_counter()
    processed = 0
    pair_count = 0

    torch.cuda.reset_peak_memory_stats()

    try:

        for i in pending:

            score, logits, count = score_query(
                groups[i],
                candidates[i],
                config
            )

            scores[i] = score
            review_logits[i] = logits
            counts[i] = count

            done[i] = True

            processed += 1
            pair_count += TOP * count

            if processed % 10 == 0:

                elapsed = (
                    time.perf_counter() - start
                )

                print(json.dumps({
                    "mode": name,
                    "completed": int(done.sum()),
                    "total": PILOT_QUERIES,
                    "elapsed_seconds": round(
                        elapsed, 2
                    ),
                    "review_pairs_per_second": round(
                        pair_count / max(elapsed, 1e-8),
                        2
                    ),
                    "peak_vram_gb": round(
                        torch.cuda.max_memory_allocated()
                        / 1024**3,
                        3
                    )
                }), flush=True)

                checkpoint(
                    path,
                    scores,
                    review_logits,
                    counts,
                    done,
                    config
                )

    finally:

        checkpoint(
            path,
            scores,
            review_logits,
            counts,
            done,
            config
        )

    assert done.all()
    assert np.isfinite(scores).all()

    score_bank[name] = scores

def zscore(x):

    return (
        x - x.mean(axis=1, keepdims=True)
    ) / (
        x.std(axis=1, keepdims=True)
        + 1e-8
    )

def ranks_of(ranked):

    hit = ranked == gold[:, None]

    return np.where(
        hit.any(axis=1),
        hit.argmax(axis=1) + 1,
        100000
    )

baseline = ranks_of(reference_ids)

def evaluate(ranks, reference=baseline):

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

def rank_score(score, protect=0):

    tail = np.argsort(
        -score[:, protect:],
        axis=1,
        kind="stable"
    ) + protect

    prefix = np.broadcast_to(
        np.arange(protect)[None, :],
        (len(score), protect)
    )

    order = np.concatenate([
        prefix, tail
    ], axis=1)

    ranked = np.concatenate([
        np.take_along_axis(
            candidates, order, axis=1
        ),
        reference_ids[:, TOP:]
    ], axis=1)

    return ranks_of(ranked)

print("\n===== V159B PILOT BASELINE =====")

print(json.dumps(
    evaluate(baseline),
    indent=2
))

ce_reference = rank_score(
    score_bank["control"]
)

rank_bank = [baseline]

results = []
saved = {}

print("\n===== MATCHED CE COMPARISON =====")

for name, score in score_bank.items():

    direct = rank_score(score)

    mixed = (
        0.75 * zscore(old_combined)
        + 0.25 * zscore(score)
    )

    fused = rank_score(
        mixed,
        protect=5
    )

    result = {
        "mode": name,
        "ce_only": evaluate(
            direct,
            reference=ce_reference
        ),
        "fused": evaluate(fused)
    }

    results.append(result)

    print(json.dumps(result))

    rank_bank.extend([
        direct, fused
    ])

    saved[f"{name}_direct_ranks"] = direct
    saved[f"{name}_fused_ranks"] = fused
    saved[f"{name}_scores"] = score

print("\n===== LONG CE ENSEMBLE =====")

ensemble_results = []

for name in [
    "medium",
    "long",
    "field_balanced",
    "product_focused"
]:

    for weight in [0.25, 0.5, 0.75]:

        ce_ensemble = (
            (1.0 - weight)
            * zscore(old_ce)
            + weight
            * zscore(score_bank[name])
        )

        mixed = (
            0.75 * zscore(old_combined)
            + 0.25 * zscore(ce_ensemble)
        )

        ranks = rank_score(
            mixed,
            protect=5
        )

        result = {
            "mode": name,
            "new_ce_weight": weight,
            **evaluate(ranks)
        }

        print(json.dumps(result))

        ensemble_results.append(result)

        rank_bank.append(ranks)

print("\n===== CE FAILURE RECOVERY =====")

eligible = (
    (ce_reference > 10)
    & (ce_reference <= TOP)
)

for name, score in score_bank.items():

    ranks = rank_score(score)

    result = {
        "mode": name,
        "eligible_ce_failures": int(
            eligible.sum()
        ),
        "recovered_ce_failures": int(
            (eligible & (ranks <= 10)).sum()
        ),
        "lost_original_ce_hits": int(
            (
                (ce_reference <= 10)
                & (ranks > 10)
            ).sum()
        )
    }

    print(json.dumps(result))

oracle = np.min(
    np.stack(rank_bank),
    axis=0
)

print("\n===== V159B PILOT ORACLE =====")

print(json.dumps(
    evaluate(oracle),
    indent=2
))

np.savez_compressed(
    OUT / "results.npz",
    selected=selected,
    ids=ids,
    candidates=candidates,
    gold=gold,
    global_indices=groups,
    baseline_ranks=baseline,
    ce_reference_ranks=ce_reference,
    oracle_ranks=oracle,
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": evaluate(baseline),
        "matched_ce": results,
        "ensembles": ensemble_results,
        "oracle": evaluate(oracle)
    }, f, indent=2)

print("\nSaved:", OUT)
print("GPU inference only.")
print("Tune pilot evaluation only.")
