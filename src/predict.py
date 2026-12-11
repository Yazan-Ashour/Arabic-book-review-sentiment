import argparse
import json

import numpy as np
import torch

from src import config
from src.evaluate import load_training_params, load_transformer
from src.preprocessing import clean_text

BATCH_SIZE = 32


class SentimentPredictor:
    """Load a fine-tuned model once and predict labels with confidence scores."""

    def __init__(self, name="labr", model_key=config.BEST_MODEL, device="cpu"):
        params = load_training_params(name, model_key)
        self.level = params["level"]
        self.max_length = params["max_length"]
        self.device = device
        self.model, self.tokenizer = load_transformer(model_key, device)
        self.labels = self.model.config.id2label
        self.temperature = self._load_temperature(name, model_key)

    @staticmethod
    def _load_temperature(name, model_key):
        """Return the calibration temperature if one was fitted, else 1.0."""
        path = config.METRICS_DIR / f"{name}_{model_key}_temperature.json"
        if not path.exists():
            return 1.0
        return float(json.loads(path.read_text(encoding="utf-8"))["temperature"])

    @torch.no_grad()
    def _batch_probabilities(self, cleaned, temperature):
        """Return softmax probabilities for one batch of cleaned texts."""
        batch = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**batch).logits / temperature
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def probabilities(self, texts, temperature=None):
        """Return an array of class probabilities for a list of raw texts."""
        temperature = self.temperature if temperature is None else temperature
        cleaned = [clean_text(text, self.level) for text in texts]
        batches = [
            self._batch_probabilities(cleaned[start : start + BATCH_SIZE], temperature)
            for start in range(0, len(cleaned), BATCH_SIZE)
        ]
        return np.vstack(batches)

    def predict(self, texts, temperature=None):
        """Predict the label and confidence of one text or a list of texts."""
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        if any(not text.strip() for text in texts):
            raise ValueError("texts must not be empty")

        results = []
        for text, row in zip(texts, self.probabilities(texts, temperature)):
            best = int(row.argmax())
            results.append(
                {
                    "text": text,
                    "label": self.labels[best],
                    "confidence": round(float(row[best]), 4),
                    "probabilities": {
                        self.labels[index]: round(float(value), 4)
                        for index, value in enumerate(row)
                    },
                }
            )
        return results[0] if single else results


def main():
    """Predict labels for texts given on the command line or in a file."""
    parser = argparse.ArgumentParser(description="Predict sentiment for Arabic texts.")
    parser.add_argument("texts", nargs="*", help="texts to classify")
    parser.add_argument("--file", help="UTF-8 file with one text per line")
    parser.add_argument("--dataset", default="labr")
    parser.add_argument("--model", default=config.BEST_MODEL)
    args = parser.parse_args()

    texts = list(args.texts)
    if args.file:
        with open(args.file, encoding="utf-8") as file:
            texts.extend(line.strip() for line in file if line.strip())
    if not texts:
        parser.error("provide texts or --file")

    predictor = SentimentPredictor(args.dataset, args.model)
    print(json.dumps(predictor.predict(texts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()