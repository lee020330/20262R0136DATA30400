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
# =====================================================
# DATA304 - SUPERVISED PRODUCT RETRIEVER
# GPU: NVIDIA L4
# Train query-product pairs -> Evaluate 50k catalog
# =====================================================

import json, random, re
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SAVE = OUT / ("supervised_retriever_smoke" if a.smoke else "supervised_retriever_rebuilt")
SAVE.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = a.batch
EPOCHS = 1 if a.smoke else a.epochs
LR = 2e-5
MODEL_NAME = a.model

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

assert torch.cuda.is_available(), "CUDA GPU is required"
device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

raw = load_json(ROOT / "data/catalog.json")
train = load_json(ROOT / "data/train_gold.json")
split = load_json(OUT / "data_split.json")
pids = [str(p) for p in load_json(OUT / "product_ids.json")]

if isinstance(raw, list):
    products = raw
else:
    obj = raw.get("products", raw.get("items", raw))
    products = (
        obj if isinstance(obj, list)
        else [dict(v, item_id=k) for k, v in obj.items()]
    )

def pid_of(p):
    return str(p.get("item_id", p.get("product_id", p.get("id"))))

by_id = {pid_of(p): p for p in products}
assert len(by_id) == len(pids) == 50000
assert set(by_id) == set(pids)

products = [by_id[p] for p in pids]
pid_to_idx = {p: i for i, p in enumerate(pids)}

def textify(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return " ".join(textify(x) for x in v)
    if isinstance(v, dict):
        return " ".join(textify(x) for x in v.values())
    return str(v)

def review_text(r):
    if not isinstance(r, dict):
        return textify(r)
    fields = (
        "title", "summary", "text",
        "reviewText", "review_text", "body"
    )
    parts = [textify(r.get(k)) for k in fields if r.get(k)]
    return " ".join(parts) if parts else textify(r)

def query_text(row):
    reviews = row["reviews"]
    return " ".join(
        review_text(r) for r in reviews
    )[:3500]

product_texts = []
for p in products:
    title = textify(p.get("title", ""))
    store = textify(p.get("store", p.get("brand", "")))
    features = textify(p.get("features", ""))
    desc = textify(p.get("description", ""))

    product_texts.append(
        (title + ". " + store + ". " +
         features[:600] + ". " + desc[:500])
    )

queries = [query_text(r) for r in train]
gold = np.array([
    pid_to_idx[str(r["item_id"])]
    for r in train
], dtype=np.int64)

train_idx = np.array(split["train_indices"], dtype=int)
val_idx = np.array(split["val_indices"], dtype=int)

assert len(train_idx) == 18000
assert len(val_idx) == 2000
assert not np.isin(train_idx, val_idx).any()

with np.load(OUT / 'ranking_loss_comparison_v1/shared_features.npz', allow_pickle=False) as saved:
    assert np.array_equal(gold[val_idx], saved['val_gold']), 'Validation ID/order mismatch'
assert len(np.unique(gold[train_idx])) == len(train_idx), "Duplicate training products require multi-positive loss"
assert len(set(gold[train_idx]) & set(gold[val_idx])) == 0, 'Train/validation product overlap'
if a.smoke:
    train_idx = train_idx[:32]
    val_idx = val_idx[:32]
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME).to(device)

class PairDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = int(self.indices[i])
        return queries[j], product_texts[gold[j]]

def collate(batch):
    q, p = zip(*batch)
    qt = tokenizer(
        list(q), padding=True, truncation=True,
        max_length=320, return_tensors="pt"
    )
    pt = tokenizer(
        list(p), padding=True, truncation=True,
        max_length=192, return_tensors="pt"
    )
    return qt, pt

loader = DataLoader(
    PairDataset(train_idx),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate,
    num_workers=0
)

def encode_batch(tokens):
    tokens = {
        k: v.to(device)
        for k, v in tokens.items()
    }
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
        output = encoder(**tokens).last_hidden_state
    output = output.float()
    mask = tokens["attention_mask"].unsqueeze(-1)
    vectors = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
    return F.normalize(vectors, p=2, dim=-1)

@torch.no_grad()
def embed_texts(texts, max_length, batch_size=64):
    encoder.eval()
    result = []

    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="Encoding",
        leave=False
    ):
        chunk = texts[start:start+batch_size]
        tokens = tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        vec = encode_batch(tokens)
        result.append(vec.cpu())

    return torch.cat(result).numpy().astype(np.float32)

@torch.no_grad()
def evaluate_retriever():
    product_emb = embed_texts(product_texts, 192)
    val_emb = embed_texts([queries[i] for i in val_idx], 320)

    # GPU matrix multiplication in batches
    p_tensor = torch.from_numpy(product_emb).to(device)
    predictions = []
    score_chunks = []

    for start in range(0, len(val_emb), 64):
        q = torch.from_numpy(
            val_emb[start:start+64]
        ).to(device)

        sims = q @ p_tensor.T
        top = torch.topk(sims, k=100, dim=1)
        predictions.append(top.indices.cpu().numpy())
        score_chunks.append(top.values.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)

    labels = gold[val_idx]
    r10 = np.mean(
        np.any(predictions[:, :10] == labels[:, None], axis=1)
    )
    r100 = np.mean(
        np.any(predictions == labels[:, None], axis=1)
    )
    return r10, r100, predictions, np.concatenate(score_chunks), product_emb, val_emb

optimizer = torch.optim.AdamW(
    encoder.parameters(), lr=LR, weight_decay=0.01
)

best_coverage = -1

for epoch in range(1, EPOCHS + 1):
    encoder.train()
    losses = []

    for q_tokens, p_tokens in tqdm(
        loader, desc=f"Training epoch {epoch}"
    ):
        optimizer.zero_grad(set_to_none=True)

        q = encode_batch(q_tokens)
        p = encode_batch(p_tokens)

        # In-batch contrastive learning
        logits = (q @ p.T) / 0.05

        labels = torch.arange(
            len(q), device=device
        )

        loss = (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.T, labels)
        ) / 2

        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    if a.smoke:
        print('SMOKE FINISHED: training steps successful')
        break
    r10, r100, predictions, scores, product_emb, val_emb = evaluate_retriever()

    print(f"\n=== EPOCH {epoch} ===")
    print("Mean training loss:", np.mean(losses))
    print(f"Recall@10:       {r10:.4f}")
    print(f"Top-100 coverage: {r100:.4f}")

    if r100 > best_coverage:
        best_coverage = r100
        encoder.save_pretrained(SAVE)
        tokenizer.save_pretrained(SAVE)
        np.save(SAVE / "val_top100.npy", predictions)
        np.save(SAVE / "val_top100_scores.npy", scores)
        np.save(SAVE / "product_embeddings.npy", product_emb)
        np.save(SAVE / "val_query_embeddings.npy", val_emb)
        print("Best checkpoint saved")

    if r100 >= 0.95:
        print("Top-100 target achieved!")
        break

print("\n====================================")
if not a.smoke:
    print(f"BEST TOP-100 COVERAGE: {best_coverage:.4f}")
if not a.smoke:
    print("Saved model:", SAVE)
print("====================================")
