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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
OUT = O / "full_corpus_dense_v175"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()
TOP = 500
BATCH = 16

assert torch.cuda.is_available()

device = torch.device("cuda")

def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

tune = load(
    O / "independent_evidence_v121d2/tune_features.npz"
)

hold = load(
    O / "independent_evidence_v121e2/fixed_holdout.npz"
)

products = load(
    O / "large_scale_dense_v173/full_product_embeddings.npz"
)

queries = load(
    O / "large_scale_dense_v173/all_query_embeddings.npz"
)

v171 = load(
    O / "dual_stage_ranking_v171/results.npz"
)

v173 = load(
    O / "large_scale_dense_v173/results.npz"
)

v174 = load(
    O / "discriminative_ce_v174/results.npz"
)

ids = hold["ids"]
gold = hold["gold"].reshape(-1)
groups = hold["global_indices"].reshape(-1)

for d in [v171, v173, v174]:

    assert np.array_equal(
        d["ids"], ids
    )

    assert np.array_equal(
        d["gold"].reshape(-1), gold
    )

    assert np.array_equal(
        d["global_indices"].reshape(-1),
        groups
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
    products["product_ids"],
    np.arange(50000)
)

HIDDEN = products["vectors"].shape[-1]

query_lookup = {
    int(g): i
    for i, g in enumerate(
        queries["groups"]
    )
}

assert len(query_lookup) == len(
    queries["groups"]
)

def query_rows(data):

    return np.asarray([
        query_lookup[int(g)]
        for g in data["global_indices"]
    ])

tr = query_rows(tune)
va = query_rows(hold)

P = F.normalize(
    torch.as_tensor(
        products["vectors"],
        dtype=torch.float32,
        device=device
    ),
    dim=-1
)

Q = F.normalize(
    torch.as_tensor(
        queries["vectors"],
        dtype=torch.float32,
        device=device
    ),
    dim=-1
)

M = torch.as_tensor(
    queries["available"],
    dtype=torch.bool,
    device=device
)

assert M.any(dim=1).all()
assert torch.isfinite(P).all()
assert torch.isfinite(Q).all()

class ResidualProjection(nn.Module):

    def __init__(self, hidden):

        super().__init__()

        self.down = nn.Linear(
            hidden, 128
        )

        self.up = nn.Linear(
            128, hidden
        )

    def forward(self, x):

        delta = self.up(
            F.gelu(self.down(x))
        )

        return F.normalize(
            x + delta,
            dim=-1
        )

class DenseRanker(nn.Module):

    def __init__(self):

        super().__init__()

        self.query = ResidualProjection(
            HIDDEN
        )

        self.product = ResidualProjection(
            HIDDEN
        )

def ranks_of(ranked, gold):

    hit = ranked == gold.reshape(-1, 1)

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
            1, 5, 10, 20, 30,
            50, 100, 200, 300, 500
        ]
    }

def aggregate(q, p, mask):

    values = torch.einsum(
        "brh,ph->bpr",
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

@torch.inference_mode()
def transform(mode):

    if mode == "initial":
        return P, Q

    model = DenseRanker().to(device)

    checkpoint = torch.load(
        O / f"large_scale_dense_v173/{mode}_best.pt",
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["hidden"] == HIDDEN

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    p = torch.cat([
        model.product(
            P[start:start+2048]
        )
        for start in range(
            0, len(P), 2048
        )
    ])

    q = torch.cat([
        model.query(
            Q[start:start+1024]
        )
        for start in range(
            0, len(Q), 1024
        )
    ])

    return p, q

@torch.inference_mode()
def control_replay(
    p, q, rows, data, expected
):

    results = []

    for start in range(0, 50, BATCH):

        end = min(start+BATCH, 50)

        rr = rows[start:end]

        candidate_ids = torch.as_tensor(
            data["ids"][start:end],
            dtype=torch.long,
            device=device
        )

        qq = q[rr]
        pp = p[candidate_ids]
        mm = M[rr, None, :]

        s = torch.einsum(
            "brh,bch->bcr",
            qq, pp
        )

        mean = (
            s.masked_fill(
                ~mm, 0.0
            ).sum(dim=-1)
            / mm.sum(dim=-1).clamp_min(1)
        )

        maximum = s.masked_fill(
            ~mm, -1e4
        ).max(dim=-1).values

        value = (
            0.5 * mean
            + 0.5 * maximum
        )

        results.append(
            value.cpu().numpy()
        )

    actual = np.concatenate(
        results, axis=0
    )

    error = np.abs(
        actual - expected[:50]
    )

    report = {
        "pairs": int(error.size),
        "mae": float(error.mean()),
        "max_error": float(error.max())
    }

    print(json.dumps(report))

    assert error.max() < 1e-4

@torch.inference_mode()
def retrieve(p, q, rows, name):

    ranked = []
    scores = []

    torch.cuda.reset_peak_memory_stats()

    for start in range(
        0, len(rows), BATCH
    ):

        rr = rows[start:start+BATCH]

        s = aggregate(
            q[rr],
            p,
            M[rr]
        )

        values, indices = torch.topk(
            s,
            k=TOP,
            dim=1,
            largest=True,
            sorted=True
        )

        ranked.append(
            indices.cpu().numpy()
        )

        scores.append(
            values.cpu().numpy()
        )

        completed = min(
            start+BATCH, len(rows)
        )

        if (
            completed % 160 == 0
            or completed == len(rows)
        ):

            print(json.dumps({
                "stage": name,
                "completed": completed,
                "total": len(rows),
                "elapsed_seconds": round(
                    time.perf_counter()-START,
                    2
                ),
                "peak_vram_gb": round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3,
                    3
                )
            }), flush=True)

    ranked = np.concatenate(ranked)

    scores = np.concatenate(scores)

    assert np.isfinite(scores).all()

    return ranked, scores

def order_scores(data, key):

    order = np.argsort(
        -data[key],
        axis=1,
        kind="stable"
    )

    return np.take_along_axis(
        data["ids"],
        order,
        axis=1
    )

tune_reference = order_scores(
    tune, "combined_oof"
)

hold_reference = v171[
    "best_ranked"
]

tune_base = ranks_of(
    tune_reference,
    tune["gold"]
)

hold_base = ranks_of(
    hold_reference,
    gold
)

assert np.isclose(
    (hold_base <= 10).mean(),
    0.740
)

def compare(ranks, baseline):

    gain = (
        (baseline > 10)
        & (ranks <= 10)
    )

    loss = (
        (baseline <= 10)
        & (ranks > 10)
    )

    return {
        **metrics(ranks),
        "gain": int(gain.sum()),
        "loss": int(loss.sum()),
        "net_gain": int(
            gain.sum()-loss.sum()
        )
    }

modes = [
    "initial",
    "train_3000",
    "train_18000"
]

bank = {
    "tune": {},
    "holdout": {}
}

saved = {}

print("===== V175 DATA STATUS =====")

print(json.dumps({
    "catalog_size": len(P),
    "query_groups": len(Q),
    "hidden": HIDDEN,
    "gpu": torch.cuda.get_device_name(0)
}, indent=2))

for mode in modes:

    path = OUT / f"{mode}_retrieval.npz"

    if path.exists():

        cache = load(path)

        assert np.array_equal(
            cache["tune_groups"],
            tune["global_indices"]
        )

        assert np.array_equal(
            cache["holdout_groups"],
            groups
        )

        tune_ranked = cache["tune_ranked"]
        hold_ranked = cache["holdout_ranked"]

        print("Loaded cache:", mode)

    else:

        p, q = transform(mode)

        print(
            "\n===== V175 CONTROL:",
            mode,
            "====="
        )

        control_replay(
            p, q, va, hold,
            v173[f"{mode}_holdout_scores"]
        )

        tune_ranked, tune_scores = retrieve(
            p, q, tr,
            mode + "_tune"
        )

        hold_ranked, hold_scores = retrieve(
            p, q, va,
            mode + "_holdout"
        )

        np.savez_compressed(
            path,
            tune_groups=tune["global_indices"],
            holdout_groups=groups,
            tune_ranked=tune_ranked,
            tune_scores=tune_scores,
            holdout_ranked=hold_ranked,
            holdout_scores=hold_scores
        )

        del p, q

        torch.cuda.empty_cache()

    bank["tune"][mode] = tune_ranked

    bank["holdout"][mode] = hold_ranked

    ranks = ranks_of(
        hold_ranked, gold
    )

    saved[f"{mode}_direct_ranks"] = ranks

    print("\n===== V175 RETRIEVAL RESULT =====")

    print(json.dumps({
        "model": mode,
        **metrics(ranks)
    }, indent=2))

def union_rows(arrays, width=None):

    N = len(arrays[0])

    merged = []

    for i in range(N):

        row = []
        seen = set()

        for array in arrays:

            for pid in array[i]:

                pid = int(pid)

                if pid < 0 or pid in seen:
                    continue

                row.append(pid)
                seen.add(pid)

        merged.append(row)

    if width is None:
        width = max(map(len, merged))

    result = np.full(
        (N, width),
        -1,
        dtype=np.int32
    )

    for i, row in enumerate(merged):

        row = row[:width]

        result[i, :len(row)] = row

    return result

old_missing = ~(
    ids == gold[:, None]
).any(axis=1)

expanded_missing = ~(
    hold_reference == gold[:, None]
).any(axis=1)

print("\n===== V175 CANDIDATE RECOVERY =====")

recovery = []

for name, ranked in bank["holdout"].items():

    for k in [50, 100, 200, 300, 500]:

        hit = (
            ranked[:, :k]
            == gold[:, None]
        ).any(axis=1)

        result = {
            "model": name,
            "budget": k,
            "old_missing_recovered": int(
                (hit & old_missing).sum()
            ),
            "expanded_missing_recovered": int(
                (hit & expanded_missing).sum()
            ),
            "union_recall": float(
                (
                    hit | ~expanded_missing
                ).mean()
            )
        }

        recovery.append(result)

        print(json.dumps(result))

full_union = union_rows([
    hold_reference,
    *bank["holdout"].values()
])

union_hit = (
    full_union == gold[:, None]
).any(axis=1)

print("\n===== V175 FULL UNION =====")

union_report = {
    "mean_candidates": float(
        (full_union >= 0).sum(axis=1).mean()
    ),
    "max_candidates": int(
        (full_union >= 0).sum(axis=1).max()
    ),
    "candidate_recall": float(
        union_hit.mean()
    ),
    "new_unique_gold": int(
        (union_hit & expanded_missing).sum()
    )
}

print(json.dumps(
    union_report,
    indent=2
))

def retrieval_consensus(source, limit):

    arrays = list(source.values())

    result = np.full(
        (len(arrays[0]), limit),
        -1,
        dtype=np.int32
    )

    for i in range(len(result)):

        scores = {}

        for ranked in arrays:

            for pos, pid in enumerate(
                ranked[i, :limit], 1
            ):

                pid = int(pid)

                scores[pid] = (
                    scores.get(pid, 0.0)
                    + 1.0 / (30 + pos)
                )

        ordered = sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        result[i] = ordered[:limit]

    return result

for split in ["tune", "holdout"]:

    bank[split]["consensus"] = (
        retrieval_consensus(
            bank[split], TOP
        )
    )

consensus_ranks = ranks_of(
    bank["holdout"]["consensus"],
    gold
)

saved["consensus_direct_ranks"] = (
    consensus_ranks
)

print("\n===== V175 RETRIEVAL CONSENSUS =====")

print(json.dumps(
    metrics(consensus_ranks),
    indent=2
))

def fuse(
    reference,
    retrieval,
    alpha,
    protect,
    budget
):

    result = np.full(
        (
            len(reference),
            reference.shape[1]+budget
        ),
        -1,
        dtype=np.int32
    )

    for i in range(len(reference)):

        ref = [
            int(p)
            for p in reference[i]
            if p >= 0
        ]

        ret = [
            int(p)
            for p in retrieval[i, :budget]
            if p >= 0
        ]

        scores = {}

        for j, pid in enumerate(ref, 1):

            scores[pid] = (
                (1-alpha) / (30+j)
            )

        for j, pid in enumerate(ret, 1):

            scores[pid] = (
                scores.get(pid, 0.0)
                + alpha / (30+j)
            )

        prefix = ref[:protect]

        protected = set(prefix)

        ordered = sorted(
            (
                p for p in scores
                if p not in protected
            ),
            key=scores.get,
            reverse=True
        )

        row = prefix + ordered

        result[i, :len(row)] = row

    return result

configs = []

print("\n===== V175 TUNE SELECTION =====")

for mode, ranked in bank["tune"].items():

    for alpha in [
        0.0, 0.05, 0.1,
        0.2, 0.3, 0.4
    ]:

        for budget in [50, 100, 300]:

            result = fuse(
                tune_reference,
                ranked,
                alpha,
                5,
                budget
            )

            ranks = ranks_of(
                result,
                tune["gold"]
            )

            configs.append({
                "mode": mode,
                "alpha": alpha,
                "budget": budget,
                "protect": 5,
                **compare(
                    ranks,
                    tune_base
                )
            })

selected = max(
    configs,
    key=lambda x: (
        x["R@10"],
        -x["alpha"],
        -x["budget"]
    )
)

print(json.dumps(
    selected,
    indent=2
))

final_ranked = fuse(
    hold_reference,
    bank["holdout"][selected["mode"]],
    selected["alpha"],
    selected["protect"],
    selected["budget"]
)

final_ranks = ranks_of(
    final_ranked,
    gold
)

final_result = compare(
    final_ranks,
    hold_base
)

print("\n===== V175 HOLDOUT RESULT =====")

print(json.dumps(
    final_result,
    indent=2
))

old_oracle = v174[
    "global_oracle"
]

oracle = np.min(
    np.stack([
        hold_base,
        final_ranks,
        *saved.values()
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
    ids=ids,
    gold=gold,
    global_indices=groups,
    baseline_ranks=hold_base,
    baseline_ranked=hold_reference,
    final_ranked=final_ranked,
    final_ranks=final_ranks,
    full_union=full_union,
    global_oracle=new_oracle,
    oracle_ranks=oracle,
    **{
        f"retrieved_{name}": value
        for name, value in bank["holdout"].items()
    },
    **saved
)

with open(
    OUT / "summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "baseline": metrics(hold_base),
        "candidate_recovery": recovery,
        "full_union": union_report,
        "selected": selected,
        "holdout": final_result,
        "global_oracle": oracle_summary,
        "elapsed_seconds": (
            time.perf_counter()-START
        )
    }, f, indent=2)

print("\nSaved:", OUT)
print("New BERT encoding: No")
print("New model training: No")
print("Development evaluation only.")
