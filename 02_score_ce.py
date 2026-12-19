"""Score the top-100 first-stage candidates of every test query with the cross-encoder (GPU).

Inputs : outputs/test_semantic_v178/test_results.npz (candidates + reference scores),
         outputs/listwise_ce_v252_microsoft_deberta_v3_large_f8_n18000/best_model (01_train_ce.py or Drive),
         data/test_queries.json, data/catalog.json, outputs/product_ids.json
Outputs: outputs/test_ce_v255/parts/{A,B100}_*.npz   CE scores of candidate ranks 1-50 / 51-100
         outputs/test_ce_v255/submission_v255_top100_w2.csv   reference + CE only (public LB 0.80370)
Saved every 250 queries; rerun the same command to resume. ~11 h on an 8 GB GPU
(keep other GPU applications closed: on Windows a full VRAM silently spills to RAM and is 3x slower).
Usage: python 02_score_ce.py
"""

from pathlib import Path
import html
import json
import os
import re
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
CE_DIR = O / "listwise_ce_v252_microsoft_deberta_v3_large_f8_n18000"
OUT = O / "test_ce_v255"
PARTS = OUT / "parts"  # phase B parts are per-K (B60, B100, ...)
PARTS.mkdir(parents=True, exist_ok=True)

MAXLEN, PROD_LEN, PART = 384, 128, 250
EVAL_BATCH = int(os.environ.get("V255_BATCH", "32"))
W = 2.0
KMAX = int(os.environ.get("V255_K", "100"))  # candidates reranked
FINALIZE = os.environ.get("V255_FINALIZE") == "1"


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read(path):
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError:  # jsonl
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def clean(x):
    if isinstance(x, list):
        return " ".join(map(clean, x))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[\[VIDEOID:.*?\]\]", " ",
                                      html.unescape(str(x or "")))).strip()


# ------------------------------------------------------------------ data
ref_file = load(O / "test_semantic_v178/test_results.npz")
qids = ref_file["query_ids"].astype(str)
ids = ref_file["ids"].astype(np.int64)
ref_raw = ref_file["full_stacking_scores"].astype(np.float64)
ref_raw = np.where(ids >= 0, ref_raw, -np.inf)
ref_order = np.argsort(-ref_raw, axis=1, kind="stable")
cand = np.take_along_axis(ids, ref_order, axis=1)           # reference-ranked candidates
ref_sorted = np.take_along_axis(ref_raw, ref_order, axis=1)
NQ, K = cand.shape
K = min(K, KMAX)
pids = read(O / "product_ids.json")
print(f"test queries {NQ}, candidates {K}, empty slots {(cand < 0).sum()}")


def find_test_records():
    """Find the data file holding the test queries (reviews) by matching query ids."""
    want = set(qids[:20])
    for p in sorted((ROOT / "data").rglob("*.json*")):
        try:
            data = read(p)
        except Exception:
            continue
        rows = list(data.values()) if isinstance(data, dict) else data
        if not rows or not isinstance(rows[0], dict) or "reviews" not in rows[0]:
            continue
        for key in rows[0]:
            if str(rows[0][key]) in want or sum(str(r.get(key)) in want for r in rows[:2000]) >= 5:
                found = {str(r[key]): r for r in rows}
                if all(q in found for q in qids):
                    print(f"test queries from {p.relative_to(ROOT)} (key '{key}')")
                    return found
    raise SystemExit("test query file not found under data/ (looked for records with 'reviews' "
                     f"whose id matches {qids[0]})")


# ------------------------------------------------------------------ scoring
def part_path(phase, s):
    return PARTS / f"{phase}_{s:05d}.npz"


def score_phase(phase, j0, j1):
    todo = [s for s in range(0, NQ, PART) if not part_path(phase, s).exists()]
    if not todo:
        return
    test_rec = find_test_records()
    catalog = {str(r["item_id"]): r for r in read(ROOT / "data/catalog.json")}
    tokenizer = AutoTokenizer.from_pretrained(CE_DIR / "best_model")
    model = AutoModelForSequenceClassification.from_pretrained(CE_DIR / "best_model").cuda().eval()
    bf16 = torch.cuda.is_bf16_supported()
    use_tt = ("token_type_ids" in tokenizer.model_input_names
              and getattr(model.config, "type_vocab_size", 0) > 1)
    SEP = tokenizer.sep_token_id
    pcache = {}

    def product_tokens(pid):
        if pid not in pcache:
            row = catalog[str(pids[pid])]
            title = tokenizer.encode(clean(row.get("title", "")), add_special_tokens=False,
                                     truncation=True, max_length=PROD_LEN // 2)
            rest = tokenizer.encode(" ".join(clean(row.get(k, "")) for k in ("store", "features", "description")),
                                    add_special_tokens=False, truncation=True,
                                    max_length=max(1, PROD_LEN - len(title) - 1))
            pcache[pid] = title + [SEP] + rest
        return pcache[pid]

    def query_tokens(rec):  # identical to V252 (round-robin review budget)
        texts = [clean(r.get("text", "")) for r in rec["reviews"] if isinstance(r, dict)]
        toks = [tokenizer.encode(t, add_special_tokens=False, truncation=True, max_length=MAXLEN)
                for t in texts if t][:5] or [[]]
        budget = MAXLEN - PROD_LEN - 4 - (len(toks) - 1)
        take = [0] * len(toks)
        while budget > 0 and any(take[i] < len(toks[i]) for i in range(len(toks))):
            for i in range(len(toks)):
                if budget > 0 and take[i] < len(toks[i]):
                    take[i] += 1
                    budget -= 1
        out = []
        for i, t in enumerate(toks):
            out += t[:take[i]] + ([SEP] if i < len(toks) - 1 else [])
        return out

    def encode(q, pid):
        p = product_tokens(pid)
        x = [tokenizer.cls_token_id] + q + [SEP] + p + [SEP]
        item = {"input_ids": x, "attention_mask": [1] * len(x)}
        if use_tt:
            item["token_type_ids"] = [0] * (len(q) + 2) + [1] * (len(p) + 1)
        return item

    @torch.inference_mode()
    def forward(items):
        try:
            batch = tokenizer.pad(items, padding=True, return_tensors="pt")
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                return model(**batch).logits.reshape(-1).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            torch.cuda.empty_cache()
            h = len(items) // 2
            return np.concatenate([forward(items[:h]), forward(items[h:])])

    t0, done, part_times = time.perf_counter(), 0, []
    for n, s in enumerate(todo, 1):
        rows = range(s, min(s + PART, NQ))
        out = np.full((len(rows), j1 - j0), -1e9, dtype=np.float32)
        qtok = {i: query_tokens(test_rec[qids[i]]) for i in rows}
        pairs = [(i, j) for i in rows for j in range(j0, j1) if cand[i, j] >= 0]
        # length-sorted batches: similar lengths together -> far less padding
        pairs.sort(key=lambda ij: len(qtok[ij[0]]) + len(product_tokens(int(cand[ij]))))
        for b in range(0, len(pairs), EVAL_BATCH):
            chunk = pairs[b:b + EVAL_BATCH]
            for (i, j), v in zip(chunk, forward([encode(qtok[i], int(cand[i, j])) for i, j in chunk])):
                out[i - s, j - j0] = v
        np.savez_compressed(part_path(phase, s), ce=out, cand=cand[s:s + len(rows), j0:j1])
        torch.cuda.empty_cache()   # variable-length batches fragment VRAM; on Windows that spills to RAM and crawls
        done += len(rows)
        part_min = (time.perf_counter() - t0) / 60 - sum(part_times)
        part_times.append(part_min)
        el = time.perf_counter() - t0
        recent = np.mean(part_times[-3:])
        print(f"phase {phase}: {s + len(rows)}/{NQ} queries  last part {part_min:.1f} min  "
              f"eta {recent * len([x for x in todo if x > s]) / 60:.2f} h "
              f"(VRAM reserved {torch.cuda.memory_reserved() / 1024**3:.1f} GB)", flush=True)


def gather(phase, j0, j1):
    paths = [part_path(phase, s) for s in range(0, NQ, PART)]
    if not all(p.exists() for p in paths):
        return None
    parts = [load(p) for p in paths]
    ce = np.concatenate([p["ce"] for p in parts])
    assert np.array_equal(np.concatenate([p["cand"] for p in parts]), cand[:, j0:j1]), "candidate mismatch"
    return ce.astype(np.float64)


# ------------------------------------------------------------------ run
if not FINALIZE:
    score_phase("A", 0, 50)
    score_phase(f"B{K}", 50, K)

ce_a = gather("A", 0, 50)
if ce_a is None:
    raise SystemExit("phase A (ranks 1-50) not finished yet; rerun without V255_FINALIZE")
ce_b = gather(f"B{K}", 50, K)
k = K if ce_b is not None else 50
ce = np.concatenate([ce_a, ce_b], axis=1) if ce_b is not None else ce_a


def zrow(x):
    valid = x > -1e8
    m = np.where(valid, x, np.nan)
    mu, sd = np.nanmean(m, 1, keepdims=True), np.nanstd(m, 1, keepdims=True)
    return np.where(valid, (x - mu) / np.maximum(sd, 1e-8), -1e9)


ref_k = np.where(np.isfinite(ref_sorted[:, :k]), ref_sorted[:, :k], -1e9)
fused = zrow(ref_k) + W * zrow(ce[:, :k])
fused = np.where(cand[:, :k] >= 0, fused, -np.inf)
top = np.take_along_axis(cand[:, :k], np.argsort(-fused, axis=1, kind="stable")[:, :10], axis=1)
assert (top >= 0).all(), "fewer than 10 valid candidates for some query"

csv = OUT / f"submission_v255_top{k}_w{W:g}.csv"
with csv.open("w", encoding="utf-8", newline="") as f:
    f.write("query_id," + ",".join(f"item_id_{i}" for i in range(1, 11)) + "\n")
    for q, row in zip(qids, top):
        f.write(q + "," + ",".join(str(pids[int(p)]) for p in row) + "\n")

same_top1 = float((top[:, 0] == cand[:, 0]).mean())
print(f"\nwrote {csv.relative_to(ROOT)}  ({NQ} rows, top-{k} fusion, w={W})")
print(f"sanity: top-1 unchanged vs reference ranking for {same_top1:.1%} of queries")
