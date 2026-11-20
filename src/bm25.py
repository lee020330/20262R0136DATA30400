
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())


def load_catalog():
    with open(DATA_DIR / "catalog.json", "r", encoding="utf-8") as f:
        return json.load(f)



def product_to_text(product):
    title = str(product.get("title", "") or "")
    store = str(product.get("store", "") or "")
    features = str(product.get("features", "") or "")
    description = str(product.get("description", "") or "")

    return " ".join([
        title,
        title,
        title,
        store,
        features,
        features,
        description,
    ])


def reviews_to_query(reviews):
    return " ".join(
        review.get("text", "")
        for review in reviews
        if isinstance(review, dict)
    )



def main():
    catalog = load_catalog()

    with open(DATA_DIR / "train_gold.json", "r", encoding="utf-8") as f:
        train = json.load(f)

    print("Building BM25 index...")

    corpus = [
        tokenize(product_to_text(product))
        for product in catalog
    ]

    bm25 = BM25Okapi(corpus)

    print("Index built successfully.")

    # Inspect the first training instance
    sample = train[0]
    query = reviews_to_query(sample["reviews"])

    print("Review count:", len(sample["reviews"]))
    print("First review type:", type(sample["reviews"][0]).__name__)
    print("First review keys:", list(sample["reviews"][0].keys()))
    print(
    "First review field types:",
    {
        key: type(value).__name__
        for key, value in sample["reviews"][0].items()
    }
)
    print("Query token count:", len(tokenize(query)))

    # Retrieve top 10 products
    scores = bm25.get_scores(tokenize(query))
    top_indices = np.argsort(scores)[-10:][::-1]

    predicted_ids = [
        catalog[int(i)]["item_id"]
        for i in top_indices
    ]

    correct_id = sample["item_id"]

    print("Correct item found in top 10:", correct_id in predicted_ids)


if __name__ == "__main__":
    main()
