# 20262R0136DATA30400
DATA304 Fall 2026 Final Project

# DATA304 Final Project

## Which Product Are These Reviews About?

Korea University — DATA304, Fall 2026

## Objective
Match five user reviews to the corresponding product
from a catalog of 50,000 candidate products.

Evaluation metric: Recall@10.

## Project Structure
- `src/`: Python source code
- `requirements.txt`: Python dependencies
- `README.md`: Project documentation

## Environment Setup
Install the required packages:

```bash
python -m pip install -r requirements.txt

```
## Running the Project

1. Inspect the dataset:
   python src/inspect_data.py

2. Create the training/validation split:
   python src/split_data.py

3. Evaluate BM25:
   python src/evaluate.py

```

## Data Preparation
Place the provided files in the `data/` directory:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

## Development Progress
- [x] Initialize GitHub repository
- [x] Set up project structure
- [ ] Implement BM25 retrieval
- [ ] Implement dense retrieval
- [ ] Fine-tune learning-to-rank model
- [ ] Evaluate Recall@10
- [ ] Generate Kaggle predictions

