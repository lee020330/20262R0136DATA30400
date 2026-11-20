
import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from bm25 import tokenize, product_to_text, reviews_to_query

SAMPLE_SIZE = 100
TOP_K = 10

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_json(filename):
    with open(DATA_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...", flush=True)

    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")

    print("Building BM25 index...", flush=True)

    corpus = [
        tokenize(product_to_text(product))
        for product in catalog
    ]

    bm25 = BM25Okapi(corpus)

    print("BM25 index ready.", flush=True)

    with open(OUTPUT_DIR / "data_split.json", "r", encoding="utf-8") as f:
       split = json.load(f)

    indices = split["val_indices"][:SAMPLE_SIZE]
    hits = 0
    results = []

    for count, index in enumerate(indices, start=1):
        sample = train[index]

        query = reviews_to_query(sample["reviews"])
        scores = bm25.get_scores(tokenize(query))

        top_indices = np.argsort(scores)[-TOP_K:][::-1]

        predicted_ids = [
            catalog[int(i)]["item_id"]
            for i in top_indices
        ]

        hit = sample["item_id"] in predicted_ids
        hits += int(hit)

        results.append({
            "query_id": sample["query_id"],
            "correct_item_id": sample["item_id"],
            "predicted_ids": predicted_ids,
            "hit": bool(hit)
        })

        if count % 10 == 0:
            print(
                f"Evaluated {count}/{len(indices)} | "
                f"Recall@10: {hits / count:.4f}",
                flush=True
            )

    recall = hits / len(indices)

    print("\n======================")
    print(f"BM25 Recall@10: {recall:.4f}")
    print(f"Hits: {hits}/{len(indices)}")
    print("======================")

    output_file = OUTPUT_DIR / "bm25_validation.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Saved:", output_file)


if __name__ == "__main__":
    main()
