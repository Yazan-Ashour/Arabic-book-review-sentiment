import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from src import config
from src.data import load_splits
from src.evaluate import load_training_params, load_transformer, prediction_path

ECE_BINS = 10


@torch.no_grad()
def compute_logits(model, tokenizer, texts, max_length, batch_size=config.EVAL_BATCH_SIZE):
    """Return raw logits for texts, batching by length for speed."""
    order = np.argsort([len(text) for text in texts])
    logits = np.zeros((len(texts), model.config.num_labels))
    for start in range(0, len(texts), batch_size):
        indices = order[start : start + batch_size]
        batch = tokenizer(
            [texts[index] for index in indices],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        logits[indices] = model(**batch).logits.numpy()
    return logits


def negative_log_likelihood(log_temperature, logits, labels):
    """Return the mean negative log-likelihood at a given log temperature."""
    scaled = log_softmax(logits / np.exp(log_temperature), axis=1)
    return -scaled[np.arange(len(labels)), labels].mean()


def fit_temperature(logits, labels):
    """Find the temperature that minimizes validation negative log-likelihood."""
    result = minimize_scalar(
        negative_log_likelihood, bounds=(-3, 3), args=(logits, labels), method="bounded"
    )
    return float(np.exp(result.x))


def expected_calibration_error(probabilities, labels, bins=ECE_BINS):
    """Return the expected calibration error with equal-width confidence bins."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def calibration_scores(probabilities, labels):
    """Return ECE, negative log-likelihood and mean confidence."""
    picked = probabilities[np.arange(len(labels)), labels]
    return {
        "ece": round(expected_calibration_error(probabilities, labels), 4),
        "nll": round(float(-np.log(np.clip(picked, 1e-12, 1)).mean()), 4),
        "mean_confidence": round(float(probabilities.max(axis=1).mean()), 4),
    }


def load_validation_logits(name, model_key):
    """Compute validation logits once and cache them on disk."""
    cache = config.PREDICTIONS_DIR / f"{name}_{model_key}_validation_logits.npy"
    params = load_training_params(name, model_key)
    validation = load_splits(name, params["level"], names=("validation",))["validation"]
    if cache.exists():
        return np.load(cache), validation["label_id"].to_numpy()
    model, tokenizer = load_transformer(model_key, "cpu")
    logits = compute_logits(model, tokenizer, validation["text"].tolist(), params["max_length"])
    np.save(cache, logits)
    return logits, validation["label_id"].to_numpy()


def calibrate(name, model_key=config.BEST_MODEL):
    """Fit a temperature on validation, report its effect on test and save it."""
    logits, labels = load_validation_logits(name, model_key)
    temperature = fit_temperature(logits, labels)

    test = pd.read_csv(prediction_path(name, model_key))
    columns = [column for column in test.columns if column.startswith("prob_")]
    test_log_probabilities = np.log(np.clip(test[columns].to_numpy(), 1e-12, 1))
    test_labels = test["y_true"].to_numpy()

    summary = {
        "temperature": round(temperature, 4),
        "validation_before": calibration_scores(softmax(logits, axis=1), labels),
        "validation_after": calibration_scores(softmax(logits / temperature, axis=1), labels),
        "test_before": calibration_scores(softmax(test_log_probabilities, axis=1), test_labels),
        "test_after": calibration_scores(
            softmax(test_log_probabilities / temperature, axis=1), test_labels
        ),
    }
    path = config.METRICS_DIR / f"{name}_{model_key}_temperature.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary