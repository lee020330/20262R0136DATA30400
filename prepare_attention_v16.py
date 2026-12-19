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
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MODEL = OUT / "supervised_retriever_rebuilt"
SAVE = OUT / "multi_review_attention_v16"
SAVE.mkdir(parents=True, exist_ok=True)

assert torch.cuda.is_available()

device = "cuda"
batch_size = 64

with open(ROOT / "data/train_gold.json", encoding="utf-8-sig") as f:
    rows = json.load(f)

with open(OUT / "data_split.json", encoding="utf-8-sig") as f:
    split = json.load(f)

with open(OUT / "product_ids.json", encoding="utf-8-sig") as f:
    product_ids = json.load(f)

pid_map = {p: i for i, p in enumerate(product_ids)}

train_idx = np.asarray(split["train_indices"])
val_idx = np.asarray(split["val_indices"])

assert len(train_idx) == 18000
assert len(val_idx) == 2000
assert not np.isin(train_idx, val_idx).any()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)

model = AutoModel.from_pretrained(
    MODEL, local_files_only=True
).to(device).eval()

dim = model.config.hidden_size

def review_text(r):
    if not isinstance(r, dict):
        return str(r or "")
    fields = [
        "title", "summary", "text",
        "reviewText", "review_text", "body"
    ]
    return " ".join(
        str(r[k]) for k in fields if r.get(k)
    )

@torch.inference_mode()
def encode(texts):
    tokens = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    ).to(device)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported()
    ):
        hidden = model(**tokens).last_hidden_state

    mask = tokens["attention_mask"].unsqueeze(-1)

    emb = (
        (hidden.float() * mask).sum(1)
        / mask.sum(1).clamp(min=1)
    )

    return F.normalize(
        emb, dim=-1
    ).cpu().numpy()

def process(indices, name):
    embeddings = np.zeros(
        (len(indices), 5, dim),
        dtype=np.float16
    )

    mask = np.zeros(
        (len(indices), 5),
        dtype=bool
    )

    texts = []
    positions = []
    gold = []

    for i, idx in enumerate(indices):
        row = rows[int(idx)]
        gold.append(pid_map[row["item_id"]])

        for j, r in enumerate(row["reviews"][:5]):
            text = review_text(r)

            if text.strip():
                texts.append(text)
                positions.append((i, j))
                mask[i, j] = True

    for start in tqdm(
        range(0, len(texts), batch_size),
        desc=name
    ):
        vec = encode(
            texts[start:start + batch_size]
        )

        for k, (i, j) in enumerate(
            positions[start:start + batch_size]
        ):
            embeddings[i, j] = vec[k]

    np.save(
        SAVE / f"{name}_review_embeddings.npy",
        embeddings
    )

    np.save(
        SAVE / f"{name}_review_mask.npy",
        mask
    )

    np.save(
        SAVE / f"{name}_gold.npy",
        np.asarray(gold, dtype=np.int32)
    )

    np.save(
        SAVE / f"{name}_indices.npy",
        indices
    )

    print(name, embeddings.shape, flush=True)

process(train_idx, "train")
process(val_idx, "val")

print("===== FINISHED =====")