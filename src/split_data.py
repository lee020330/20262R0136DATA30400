import json
import random
from pathlib import Path

SEED = 42
VAL_SIZE = 2000

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def main():
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

	with open(DATA_DIR / "train_gold.json", "r", encoding="utf-8") as f:
		data = json.load(f)

	indices = list(range(len(data)))

	rng = random.Random(SEED)
	rng.shuffle(indices)

	val_indices = indices[:VAL_SIZE]
	train_indices = indices[VAL_SIZE:]

	assert len(set(train_indices) & set(val_indices)) == 0
	assert len(train_indices) + len(val_indices) == len(data)

	split = {
		"seed": SEED,
		"train_indices": train_indices,
		"val_indices": val_indices,
	}

	output_file = OUTPUT_DIR / "data_split.json"

	with open(output_file, "w", encoding="utf-8") as f:
		json.dump(split, f, indent=2)

	print("Total samples:", len(data))
	print("Training samples:", len(train_indices))
	print("Validation samples:", len(val_indices))
	print("Overlap:", len(set(train_indices) & set(val_indices)))
	print("Saved split:", output_file)


if __name__ == "__main__":
	main()
