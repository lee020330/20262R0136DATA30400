
import json
from pathlib import Path

data_dir = Path("data")

files = [
    "catalog.json",
    "train_gold.json",
    "test_queries.json"
]

for filename in files:
    path = data_dir / filename

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n=== {filename} ===")
    print("Type:", type(data).__name__)
    print("Length:", len(data))

    if isinstance(data, list):
        sample = data[0]
    elif isinstance(data, dict):
        sample = next(iter(data.values()))
    else:
        sample = None

    if isinstance(sample, dict):
        print("Fields and types:")
        for key, value in sample.items():
            print(f"  {key}: {type(value).__name__}")
    else:
        print("Sample type:", type(sample).__name__)

taxonomy_path = data_dir / "category_taxonomy.txt"

with open(taxonomy_path, "r", encoding="utf-8") as f:
    categories = [line.strip() for line in f if line.strip()]

print("\nCategory paths:", len(categories))
