import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import load_splits
from src.finetune import load_label2id


def prediction_path(name, model_key):
    """Return the path of the saved test predictions of a model."""
    return config.PREDICTIONS_DIR / f"{name}_{model_key}_test.csv"


def class_names(name):
    """Return the class names ordered by label id."""
    label2id = load_label2id(name)
    return [label for label, _ in sorted(label2id.items(), key=lambda item: item[1])]


def load_training_params(name, model_key):
    """Load the training parameters of the saved transformer."""
    seed = config.FINAL_SEEDS[0]
    path = config.METRICS_DIR / f"{name}_{model_key}_final_seed{seed}.json"
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def load_baseline_level(name):
    """Return the cleaning level the baseline was trained with."""
    path = config.METRICS_DIR / f"{name}_baseline_best.json"
    return json.loads(path.read_text(encoding="utf-8"))["preprocessing_level"]


def load_transformer(model_key, device):
    """Load a saved fine-tuned model and its tokenizer."""
    model_dir = str(config.MODELS_DIR / model_key)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer


@torch.no_grad()
def predict_probabilities(model, tokenizer, texts, max_length, batch_size, device):
    """Return softmax probabilities for texts, batching by length for speed."""
    order = np.argsort([len(text) for text in texts])
    probabilities = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        indices = order[start : start + batch_size]
        batch = tokenizer(
            [texts[index] for index in indices],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        probabilities[indices] = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
    return probabilities


def save_predictions(name, model_key, labels, probabilities, overwrite=False):
    """Save test predictions, refusing to overwrite unless asked."""
    path = prediction_path(name, model_key)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; the test set is evaluated once")
    frame = pd.DataFrame(
        probabilities, columns=[f"prob_{index}" for index in range(probabilities.shape[1])]
    )
    frame.insert(0, "row_id", np.arange(len(frame)))
    frame["y_true"] = np.asarray(labels)
    frame["y_pred"] = probabilities.argmax(axis=1)
    frame["confidence"] = probabilities.max(axis=1)
    frame.to_csv(path, index=False)
    return path


def generate_transformer_predictions(name, model_key, overwrite=False):
    """Predict the test split with a saved transformer and save the results."""
    params = load_training_params(name, model_key)
    test = load_splits(name, params["level"], names=("test",))["test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_transformer(model_key, device)
    probabilities = predict_probabilities(
        model,
        tokenizer,
        test["text"].tolist(),
        params["max_length"],
        config.EVAL_BATCH_SIZE,
        device,
    )
    return save_predictions(name, model_key, test["label_id"], probabilities, overwrite)


def generate_baseline_predictions(name, overwrite=False):
    """Predict the test split with the saved baseline and save the results."""
    pipeline = joblib.load(config.MODELS_DIR / "baseline" / f"{name}_baseline.joblib")
    test = load_splits(name, load_baseline_level(name), names=("test",))["test"]
    scores = pipeline.decision_function(test["text"])
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities = scores / scores.sum(axis=1, keepdims=True)
    return save_predictions(name, "baseline", test["label_id"], probabilities, overwrite)


def evaluate_model(frame, labels):
    """Compute accuracy, macro-F1, per-class scores and the confusion matrix."""
    y_true = frame["y_true"].to_numpy()
    y_pred = frame["y_pred"].to_numpy()
    indices = list(range(len(labels)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=indices, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 4),
                "recall": round(float(recall[index]), 4),
                "f1": round(float(f1[index]), 4),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=indices).tolist(),
    }


def plot_confusion_matrix(matrix, labels, title, path):
    """Save a row-normalised confusion matrix annotated with counts."""
    matrix = np.array(matrix)
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    for row in range(len(labels)):
        for column in range(len(labels)):
            colour = "white" if shares[row, column] > 0.5 else "black"
            axis.text(
                column,
                row,
                f"{matrix[row, column]}\n{shares[row, column]:.0%}",
                ha="center",
                va="center",
                color=colour,
            )
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def paired_bootstrap(y_true, pred_model, pred_reference, samples=config.BOOTSTRAP_SAMPLES):
    """Bootstrap the macro-F1 difference between a model and a reference.

    Both models are scored on the same resampled test rows. The p-value is
    the share of resamples in which the model is not better.
    """
    rng = np.random.default_rng(config.SEED)
    size = len(y_true)
    differences = np.empty(samples)
    for index in range(samples):
        sample = rng.integers(0, size, size)
        differences[index] = f1_score(
            y_true[sample], pred_model[sample], average="macro"
        ) - f1_score(y_true[sample], pred_reference[sample], average="macro")
    return {
        "mean_difference": round(float(differences.mean()), 4),
        "ci_95_low": round(float(np.percentile(differences, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(differences, 97.5)), 4),
        "p_value": round(float((differences <= 0).mean()), 4),
    }


def evaluate_predictions(name, model_keys, reference="baseline"):
    """Evaluate every model from its saved predictions and compare to the reference."""
    labels = class_names(name)
    frames = {
        key: pd.read_csv(prediction_path(name, key)) for key in [reference, *model_keys]
    }
    truth = frames[reference]["y_true"].to_numpy()
    for key, frame in frames.items():
        if not np.array_equal(frame["y_true"].to_numpy(), truth):
            raise ValueError(f"{key} predictions are not aligned with the reference")

    results = {}
    for key, frame in frames.items():
        results[key] = evaluate_model(frame, labels)
        plot_confusion_matrix(
            results[key]["confusion_matrix"],
            labels,
            f"{key}: test confusion matrix",
            config.FIGURES_DIR / f"{name}_{key}_test_confusion.png",
        )

    for key in model_keys:
        results[key]["bootstrap_vs_baseline"] = paired_bootstrap(
            truth, frames[key]["y_pred"].to_numpy(), frames[reference]["y_pred"].to_numpy()
        )

    (config.METRICS_DIR / f"{name}_test_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    rows = []
    for key, result in results.items():
        row = {"model": key, "accuracy": result["accuracy"], "macro_f1": result["macro_f1"]}
        for label, scores in result["per_class"].items():
            row[f"f1_{label}"] = scores["f1"]
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(config.METRICS_DIR / f"{name}_test_summary.csv", index=False)
    return results, table


def directory_size_mb(path):
    """Return the total size of all files under a directory in megabytes."""
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 2**20


def time_single_calls(function, texts):
    """Time a function on single texts after a warm-up, returning durations."""
    for text in texts[: config.LATENCY_WARMUP]:
        function(text)
    durations = []
    start = config.LATENCY_WARMUP
    for text in texts[start : start + config.LATENCY_RUNS]:
        begin = time.perf_counter()
        function(text)
        durations.append(time.perf_counter() - begin)
    return durations


def benchmark_transformer(model_key, texts, max_length):
    """Measure CPU latency, throughput, size and parameters of a transformer."""
    model, tokenizer = load_transformer(model_key, "cpu")

    def predict_one(text):
        return predict_probabilities(model, tokenizer, [text], max_length, 1, "cpu")

    durations = time_single_calls(predict_one, texts)
    begin = time.perf_counter()
    predict_probabilities(model, tokenizer, texts, max_length, config.THROUGHPUT_BATCH, "cpu")
    elapsed = time.perf_counter() - begin
    return {
        "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "size_mb": round(directory_size_mb(config.MODELS_DIR / model_key), 1),
        "latency_ms_median": round(float(np.median(durations)) * 1000, 1),
        "throughput_texts_per_s": round(len(texts) / elapsed, 1),
    }


def benchmark_baseline(name, texts):
    """Measure CPU latency, throughput and size of the baseline."""
    path = config.MODELS_DIR / "baseline" / f"{name}_baseline.joblib"
    pipeline = joblib.load(path)
    durations = time_single_calls(lambda text: pipeline.predict([text]), texts)
    begin = time.perf_counter()
    pipeline.predict(texts)
    elapsed = time.perf_counter() - begin
    return {
        "parameters_m": None,
        "size_mb": round(path.stat().st_size / 2**20, 1),
        "latency_ms_median": round(float(np.median(durations)) * 1000, 1),
        "throughput_texts_per_s": round(len(texts) / elapsed, 1),
    }


def build_cost_table(name, model_keys):
    """Build the accuracy versus cost table and save it."""
    rng = np.random.default_rng(config.SEED)
    total = config.THROUGHPUT_TEXTS
    test_results = json.loads(
        (config.METRICS_DIR / f"{name}_test_results.json").read_text(encoding="utf-8")
    )
    rows = []

    level = load_baseline_level(name)
    test = load_splits(name, level, names=("test",))["test"]
    texts = test["text"].iloc[rng.choice(len(test), total, replace=False)].tolist()
    baseline = benchmark_baseline(name, texts)
    fit_seconds = json.loads(
        (config.METRICS_DIR / f"{name}_baseline_best.json").read_text(encoding="utf-8")
    )["fit_seconds"]
    rows.append(
        {
            "model": "baseline",
            "test_macro_f1": test_results["baseline"]["macro_f1"],
            "train_seconds": fit_seconds,
            **baseline,
        }
    )

    for key in model_keys:
        params = load_training_params(name, key)
        test = load_splits(name, params["level"], names=("test",))["test"]
        sample = np.random.default_rng(config.SEED).choice(len(test), total, replace=False)
        texts = test["text"].iloc[sample].tolist()
        summary = json.loads(
            (config.METRICS_DIR / f"{name}_{key}_seeds_summary.json").read_text(encoding="utf-8")
        )
        rows.append(
            {
                "model": key,
                "test_macro_f1": test_results[key]["macro_f1"],
                "train_seconds": summary["train_seconds_mean"],
                **benchmark_transformer(key, texts, params["max_length"]),
            }
        )

    table = pd.DataFrame(rows)
    table["cpu_threads"] = torch.get_num_threads()
    table.to_csv(config.METRICS_DIR / f"{name}_cost_table.csv", index=False)
    return table