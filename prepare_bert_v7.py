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
import re
import html
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
SAVE = ROOT / 'outputs/bert_hard_negative_v7'
SAVE.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
N_TRAIN = 6000
BATCH = 32

def load(name):
    with (ROOT / 'data' / name).open(encoding='utf-8-sig') as f:
        return json.load(f)

def clean(text):
    text = html.unescape(str(text or ''))
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\[\[VIDEOID:.*?\]\]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

catalog = load('catalog.json')
train = load('train_gold.json')
with np.load(ROOT / 'outputs/boundary_confidence_v4/validation_results.npz', allow_pickle=False) as d:
    gold = d['gold']
val_ids = {f'I{int(x):05d}' for x in gold}
catalog_ids = [p['item_id'] for p in catalog]
item_index = {pid: i for i, pid in enumerate(catalog_ids)}
assert len(item_index) == len(catalog)
assert val_ids.issubset(item_index)
eligible = [q for q in train if q['item_id'] not in val_ids and q['item_id'] in item_index and any(clean(r.get('text')) for r in q.get('reviews', []))]
rng.shuffle(eligible)
eligible = eligible[:N_TRAIN]
print('Training queries:', len(eligible), flush=True)
print('Excluded validation products:', len(val_ids), flush=True)
documents = [clean(' '.join(str(p.get(k, '')) for k in ['title','store','features','description'])) for p in catalog]
print('===== BUILD TFIDF INDEX =====', flush=True)
vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=200000, sublinear_tf=True, dtype=np.float32, stop_words='english')
D = vectorizer.fit_transform(documents)

def select_reviews(q):
    reviews = [clean(r.get('text')) for r in q['reviews']]
    reviews = [r for r in reviews if r]
    R = vectorizer.transform(reviews)
    scores = np.asarray(R.multiply(vectorizer.idf_).sum(axis=1)).ravel()
    return [reviews[i] for i in np.argsort(-scores)[:3]]

print('===== HARD NEGATIVE MINING =====', flush=True)
count = 0
temp = SAVE / 'train_groups.tmp'
target = SAVE / 'train_groups.jsonl'
with temp.open('w', encoding='utf-8') as f:
    for start in range(0, len(eligible), BATCH):
        batch = eligible[start:start+BATCH]
        reviews = [select_reviews(q) for q in batch]
        Q = vectorizer.transform([' '.join(r) for r in reviews])
        S = (Q @ D.T).toarray()
        for j, q in enumerate(batch):
            pos = item_index[q['item_id']]
            scores = S[j].copy()
            scores[pos] = -np.inf
            top = np.argpartition(-scores, 99)[:100]
            top = top[np.argsort(-scores[top])]
            negatives = top[:4].tolist() + rng.choice(top[4:], size=3, replace=False).tolist()
            assert pos not in negatives and len(set(negatives)) == 7
            record = dict(query_id=q['query_id'], reviews=reviews[j], positive_id=q['item_id'], negative_ids=[catalog_ids[i] for i in negatives])
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            count += 1
        if start % 320 == 0 or count == len(eligible):
            print(f'Processed {count}/{len(eligible)}', flush=True)
temp.replace(target)
print('===== SUMMARY =====')
print('Training groups:', count)
print('Positive pairs:', count)
print('Negative pairs:', count * 7)
print('Total pairs:', count * 8)
print('Saved:', target)
print('===== FINISHED =====')
