# DATA304 Final Project — Which Product Are These Reviews About?

Student ID 2023100019 · Kaggle team `korea-dt-77` · public leaderboard Recall@10 **0.87269**

## Method in one paragraph
Two-stage ranking (first-stage candidates + learned stacking reference, then a DeBERTa-v3-large
listwise cross-encoder over the top-100) followed by a CPU-only fusion step that exploits three
properties of the data: (1) about half of the test products also occur in `train_gold.json`, so their
train reviews act as a *review memory* (BM25 review-to-review match, review-date match, rating match);
(2) products that never occur in train still have an *era* (activity period of their store, and a
classifier predicting review years from catalog text); (3) every instance is a different product,
so a *dual softmax* over all test queries discounts products claimed by many queries.

| Step | Public LB |
|---|---|
| BM25 (reviews vs. catalog text) | 0.42149 |
| First-stage retrievers (V58 / V14 / V71) | 0.50196 / 0.54960 / 0.64185 |
| Learned stacking of first-stage features (LTR) | 0.72746 |
| + cross-encoder, top-100 | 0.80370 |
| + review memory (BM25) | 0.81579 |
| + review-date and rating match | 0.84792 |
| + dual softmax | 0.86554 |
| + store / product era for unseen products | **0.87269** |

## Environment
Python 3.12, PyTorch (CUDA), one 8 GB GPU (RTX 5060 Ti). `pip install -r requirements.txt`
Random seeds are fixed to 42 in every script.

## Data
Put the provided files in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`,
`category_taxonomy.txt`. No other data is used. No external LLM API is called.

Pretrained models (downloaded from the Hugging Face Hub, none fine-tuned on Amazon product data):
`microsoft/deberta-v3-large` (cross-encoder of the final pipeline); in stage 1
`sentence-transformers/all-MiniLM-L6-v2`, `google-bert/bert-base-uncased`,
`cross-encoder/ms-marco-MiniLM-L-6-v2` and `colbert-ir/colbertv2.0`. Their training data and a note on
pilot experiments with other models (not used in the pipeline) are in `STAGE1.md`.

## Intermediate files (Google Drive)
The first stage (see `STAGE1.md`) trains several retrievers and rankers and takes many days to rerun,
so its results and the trained cross-encoder are provided: **<DRIVE LINK>**. Unpack into `outputs/`:

| File | Content | Produced by |
|---|---|---|
| `product_ids.json` | catalog index -> item_id | stage 1 |
| `test_semantic_v178/test_results.npz` | test: top-100 candidates + stacking scores | stage 1 (`build_test_semantic_v178.py`) |
| `independent_evidence_v121d2/tune_features.npz`, `supervised_stacking_v176/results.npz` | 1,000 validation instances: candidates + scores | stage 1 |
| `dynamic_negatives_v193/training_groups.npz` | mined hard negatives for 18,000 training instances | stage 1 (`mine_dynamic_negatives_v193.py`) |
| `listwise_ce_v252_.../best_model/` | trained cross-encoder | `01_train_ce.py` |
| `test_ce_v255/parts/` | cross-encoder scores of the test candidates | `02_score_ce.py` |

## Reproduce
```bash
bash run.sh            # uses the downloaded cross-encoder and scores; ends with 03_final_fusion.py (~3 min)
bash run.sh --train    # also retrains the cross-encoder (~6.5 h) before scoring (~11 h)
```
Result: `outputs/final/2023100019_final.csv`.

| Script | What it does |
|---|---|
| `01_train_ce.py` | listwise cross-encoder (1 positive + 7 mined negatives, softmax cross-entropy) |
| `02_score_ce.py` | scores the top-100 candidates of each test query, resumable |
| `03_final_fusion.py` | review memory, time, rating, era signals, global memory, dual softmax |
| `baselines.py` | BM25 / first-stage / LTR submissions of the results table |
| all other `*.py` | stage 1: retrieval, feature construction, stacking (run order in `STAGE1.md`) |
