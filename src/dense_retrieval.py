import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "google-bert/bert-base-uncased"


def main():
	device = "cuda" if torch.cuda.is_available() else "cpu"

	print("Device:", device)
	print("Loading BERT model...")

	tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
	model = AutoModel.from_pretrained(MODEL_NAME).to(device)
	model.eval()

	# Synthetic test text, not assignment reviews
	texts = [
		"A comfortable pair of running shoes.",
		"Lightweight shoes for everyday walking."
	]

	inputs = tokenizer(
		texts,
		padding=True,
		truncation=True,
		max_length=128,
		return_tensors="pt"
	).to(device)

	with torch.no_grad():
		outputs = model(**inputs)

		mask = inputs["attention_mask"].unsqueeze(-1)
		embeddings = (
			(outputs.last_hidden_state * mask).sum(dim=1)
			/ mask.sum(dim=1).clamp(min=1)
		)

	print("Embedding shape:", tuple(embeddings.shape))
	print("BERT test completed successfully.")


if __name__ == "__main__":
	main()
