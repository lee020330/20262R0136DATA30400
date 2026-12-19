"""V252: DeBERTa-v3-LARGE listwise Cross-Encoder (same recipe as V246, bigger backbone).

V246 (base) and V250 (base + hard negatives) both stopped at tune CE R@10 ~0.70 and
V246+V250 ensembling added nothing (score corr 0.97): the base model is saturated.
V252 tests model capacity. Fits 8 GB by freezing the embeddings and the lowest
V252_FREEZE layers (default 8 of 24); optional 8-bit Adam (V252_OPT=adam8bit, needs
bitsandbytes). Same data, encoding, negatives and tune-only evaluation as V246.

Env: V252_TRAIN (3000 pilot / 18000 full)  V252_EPOCHS  V252_FREEZE=8  V252_OPT=adamw|adam8bit
Usage (pilot): python train_large_ce_v252.py
"""
from pathlib import Path
import html
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
rng = np.random.default_rng(SEED)

MODEL_NAME = os.environ.get("V252_MODEL", "microsoft/deberta-v3-large")
FREEZE = int(os.environ.get("V252_FREEZE", "8"))
OPT = os.environ.get("V252_OPT", "adamw")
TRAIN_LIMIT = int(os.environ.get("V252_TRAIN", "3000"))
EPOCHS = int(os.environ.get("V252_EPOCHS", "3"))
TOPK = int(os.environ.get("V246_TOPK", "50"))
MAXLEN = int(os.environ.get("V246_MAXLEN", "384"))
PROD_LEN = int(os.environ.get("V246_PROD", "128"))
NEG = 7
QB = 1            # queries per micro-batch -> 8 sequences
ACCUM = 8         # effective 8 queries per step (same as V246)
LR = 1e-5
EVAL_BATCH = 32

ROOT = Path(__file__).resolve().parent
O = ROOT / "outputs"
tag = re.sub(r"[^a-z0-9]+", "_", MODEL_NAME.lower()).strip("_")
OUT = O / f"listwise_ce_v252_{tag}_f{FREEZE}_n{TRAIN_LIMIT}"
OUT.mkdir(parents=True, exist_ok=True)
START = time.perf_counter()

assert torch.cuda.is_available()
device = torch.device("cuda")
bf16 = torch.cuda.is_bf16_supported()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clean(x):
    if isinstance(x, list):
        return " ".join(map(clean, x))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|\[\[VIDEOID:.*?\]\]", " ",
                                      html.unescape(str(x or "")))).strip()


# ------------------------------------------------------------------ data + checks
records = read(ROOT / "data/train_gold.json")
pids = read(O / "product_ids.json")
catalog = {str(r["item_id"]): r for r in read(ROOT / "data/catalog.json")}
mined = load(O / "dynamic_negatives_v193/training_groups.npz")
tune = load(O / "independent_evidence_v121d2/tune_features.npz")
v176 = load(O / "supervised_stacking_v176/results.npz")

groups = mined["global_indices"].reshape(-1)
gold = mined["gold"].reshape(-1)
negative_ids = mined["negative_ids"]
assert groups.shape == (18000,) and negative_ids.shape == (18000, 16)
assert not (negative_ids == gold[:, None]).any()
tune_g = tune["global_indices"].reshape(-1)
tune_gold = tune["gold"].reshape(-1)
assert not np.intersect1d(groups, tune_g).size and not np.intersect1d(gold, tune_gold).size
for g, y in list(zip(groups, gold)) + list(zip(tune_g, tune_gold)):
    assert str(records[int(g)]["item_id"]) == str(pids[int(y)])

tune_ids = tune["ids"].astype(np.int64)
ref_scores = v176["full_stacking_tune_oof"].astype(np.float64)
assert ref_scores.shape == tune_ids.shape
ref_order = np.argsort(-ref_scores, axis=1, kind="stable")
ref_ranked = np.take_along_axis(tune_ids, ref_order, axis=1)
old_ce = np.take_along_axis(tune["ce"].astype(np.float64), ref_order, axis=1) if "ce" in tune else None

# ------------------------------------------------------------------ model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(device)
# DeBERTa shares relative-position tensors across layers; reentrant checkpointing
# then backprops through them twice. Non-reentrant checkpointing avoids that.
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
# freeze embeddings + lowest FREEZE encoder layers to fit 8 GB
for p_ in model.base_model.embeddings.parameters():
    p_.requires_grad = False
for layer in model.base_model.encoder.layer[:FREEZE]:
    for p_ in layer.parameters():
        p_.requires_grad = False
TRAINABLE = [p_ for p_ in model.parameters() if p_.requires_grad]
use_tt = ("token_type_ids" in tokenizer.model_input_names
          and getattr(model.config, "type_vocab_size", 0) > 1)
SEP = tokenizer.sep_token_id

product_cache, query_cache = {}, {}


def product_tokens(pid):
    pid = int(pid)
    if pid not in product_cache:
        row = catalog[str(pids[pid])]
        title = tokenizer.encode(clean(row.get("title", "")), add_special_tokens=False,
                                 truncation=True, max_length=PROD_LEN // 2)
        rest = tokenizer.encode(" ".join(clean(row.get(k, "")) for k in ("store", "features", "description")),
                                add_special_tokens=False, truncation=True,
                                max_length=max(1, PROD_LEN - len(title) - 1))
        product_cache[pid] = title + [SEP] + rest
    return product_cache[pid]


def query_tokens(g):
    """All reviews, round-robin budget so every review contributes."""
    g = int(g)
    if g not in query_cache:
        texts = [clean(r.get("text", "")) for r in records[g]["reviews"] if isinstance(r, dict)]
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
        query_cache[g] = out
    return query_cache[g]


def encode(g, pid):
    q, p = query_tokens(g), product_tokens(pid)
    # [CLS] query [SEP] product [SEP]  (same pair layout for BERT and DeBERTa-v3;
    # built by hand so it works on transformers 4.x and 5.x)
    ids = [tokenizer.cls_token_id] + q + [SEP] + p + [SEP]
    item = {"input_ids": ids, "attention_mask": [1] * len(ids)}
    if use_tt:
        item["token_type_ids"] = [0] * (len(q) + 2) + [1] * (len(p) + 1)
    return item


def forward(items):
    batch = tokenizer.pad(items, padding=True, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        return model(**batch).logits.reshape(-1).float()


@torch.inference_mode()
def score_tune():
    model.eval()
    out = np.zeros((len(tune_g), TOPK), dtype=np.float32)
    pairs = [(i, j) for i in range(len(tune_g)) for j in range(TOPK)]
    for s in range(0, len(pairs), EVAL_BATCH):
        chunk = pairs[s:s + EVAL_BATCH]
        logits = forward([encode(tune_g[i], ref_ranked[i, j]) for i, j in chunk]).cpu().numpy()
        for (i, j), v in zip(chunk, logits):
            out[i, j] = v
    model.train()
    return out


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)


def ranks_after(scores_topk):
    order = np.argsort(-scores_topk, axis=1, kind="stable")
    head = np.take_along_axis(ref_ranked[:, :TOPK], order, axis=1)
    ranked = np.concatenate([head, ref_ranked[:, TOPK:]], axis=1)
    hit = ranked == tune_gold[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 10**6)


def metrics(r):
    return {f"R@{k}": round(float((r <= k).mean()), 4) for k in (1, 5, 10, 20, 50)}


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 1e6)


def evaluate(ce):
    ref_z = zrow(ref_scores[np.arange(len(ref_scores))[:, None], ref_order[:, :TOPK]])
    ce_z = zrow(ce.astype(np.float64))
    res = {"reference": metrics(ranks_after(ref_z)), "ce_only": metrics(ranks_after(ce_z))}
    if old_ce is not None:
        res["old_ce_only"] = metrics(ranks_after(zrow(old_ce[:, :TOPK])))
    hits = {w: ranks_after(ref_z + w * ce_z) <= 10 for w in WEIGHTS}
    # honest fusion estimate: pick w on one half of tune, score on the other (2-fold)
    half = rng.permutation(len(tune_g)) < len(tune_g) // 2
    cv = 0.0
    for a, b in ((half, ~half), (~half, half)):
        w = max(WEIGHTS, key=lambda w: hits[w][a].mean())
        cv += hits[w][b].sum()
    res["fusion_R@10_by_w"] = {str(w): round(float(h.mean()), 4) for w, h in hits.items()}
    res["fusion_R@10_2fold"] = round(cv / len(tune_g), 4)
    return res


# ------------------------------------------------------------------ training
train_rows = rng.permutation(len(groups))[:TRAIN_LIMIT]
steps = math.ceil(len(train_rows) / (QB * ACCUM)) * EPOCHS
if OPT == "adam8bit":
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(TRAINABLE, lr=LR, weight_decay=0.01)
else:
    optimizer = torch.optim.AdamW(TRAINABLE, lr=LR, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
torch.cuda.reset_peak_memory_stats()

print("===== V252 SETUP =====")
print(json.dumps({"model": MODEL_NAME, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "trainable_M": round(sum(p.numel() for p in TRAINABLE) / 1e6, 1), "freeze_layers": FREEZE, "optimizer": OPT,
                  "train_queries": len(train_rows), "epochs": EPOCHS, "negatives": NEG,
                  "maxlen": MAXLEN, "product_len": PROD_LEN, "topk_eval": TOPK,
                  "optimizer_steps": steps, "token_type_ids": use_tt,
                  "gpu": torch.cuda.get_device_name(0), "out": str(OUT)}, indent=2), flush=True)

reports, best_key = [], (-1.0,)
model.train()
for epoch in range(1, EPOCHS + 1):
    order = rng.permutation(train_rows)
    t_ep, losses, seqs = time.perf_counter(), [], 0
    optimizer.zero_grad(set_to_none=True)
    for b, s in enumerate(range(0, len(order), QB), 1):
        rows = order[s:s + QB]
        items = []
        for r in rows:
            negs = rng.choice(negative_ids[r], size=NEG, replace=False)
            items += [encode(groups[r], pid) for pid in [gold[r], *negs]]
        logits = forward(items).reshape(len(rows), NEG + 1)
        loss = F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=device))
        (loss / ACCUM).backward()
        losses.append(float(loss.item()))
        seqs += len(items)
        if b % ACCUM == 0 or s + QB >= len(order):
            torch.nn.utils.clip_grad_norm_(TRAINABLE, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if b % 100 == 0:
            el = time.perf_counter() - t_ep
            print(json.dumps({"epoch": epoch, "queries": min(s + QB, len(order)), "total": len(order),
                              "loss100": round(float(np.mean(losses[-100:])), 4),
                              "seq_per_s": round(seqs / el, 1),
                              "eta_min": round(el / (s + QB) * (len(order) - s - QB) / 60, 1),
                              "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}),
                  flush=True)
    t_eval = time.perf_counter()
    ce = score_tune()
    eval_rate = len(tune_g) * TOPK / (time.perf_counter() - t_eval)
    rep = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
           "train_seq_per_s": round(seqs / (t_eval - t_ep), 1), "eval_pairs_per_s": round(eval_rate, 1),
           "tune": evaluate(ce)}
    reports.append(rep)
    print("\n===== V252 TUNE EPOCH", epoch, "=====")
    print(json.dumps(rep, indent=2), flush=True)
    key = (rep["tune"]["ce_only"]["R@10"], rep["tune"]["ce_only"]["R@20"])
    if key > best_key:
        best_key = key
        model.save_pretrained(OUT / "best_model")
        tokenizer.save_pretrained(OUT / "best_model")
        np.savez_compressed(OUT / "tune_scores.npz", global_indices=tune_g, ref_ranked=ref_ranked[:, :TOPK],
                            ce=ce, epoch=np.asarray(epoch))

summary = {"model": MODEL_NAME, "train_queries": len(train_rows), "epochs": reports,
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
           "elapsed_min": round((time.perf_counter() - START) / 60, 1),
           "holdout_used": False, "test_inference": False, "kaggle_upload": False,
           "data": "train_gold reviews + catalog only; real V193 negatives; seed 42"}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n===== V252 SUMMARY =====")
print(json.dumps({k: summary[k] for k in ("model", "train_queries", "peak_vram_gb", "elapsed_min")}, indent=2))
print("best tune ce_only:", best_key, "| holdout untouched | no test inference")
