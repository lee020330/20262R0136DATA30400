import json
from pathlib import Path


def load_json(file_path):
	with open(file_path, "r", encoding="utf-8") as f:
		return json.load(f)


def main():
	data_dir = Path("data")

	filenames = [
		"catalog.json",
		"train_gold.json",
		"test_queries.json",
	]

	for filename in filenames:
		path = data_dir / filename

		if path.exists():
			data = load_json(path)
			print(f"{filename}: {len(data)} records")
		else:
			print(f"{filename}: not found")


if __name__ == "__main__":
	main()
