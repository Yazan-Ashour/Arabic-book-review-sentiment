import gc
import json
import math
import shutil
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid, train_test_split
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src import config
from src.data import load_splits
from src.preprocessing import LEVELS

METRIC_KEYS = ("best_macro_f1", "best_accuracy", "best_epoch", "train_seconds", "peak_gpu_mb")


class WeightedTrainer(Trainer):
    """Trainer that applies per-class weights in the cross-entropy loss."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_function = nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))
        loss = loss_function(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_class_weights(labels, alpha, num_classes):
    """Return weights (n_max / n_c) ** alpha for each class."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    return torch.tensor((counts.max() / counts) ** alpha, dtype=torch.float)


def compute_metrics(eval_prediction):
    """Compute accuracy and macro-F1 from Trainer predictions."""
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def load_label2id(name):
    """Load the label mapping saved with the dataset splits."""
    path = config.SPLITS_DIR / name / "split_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["label2id"]


def get_max_length(name, model_key):
    """Return the max sequence length chosen by the token length analysis."""
    path = config.METRICS_DIR / f"{name}_max_length.json"
    if not path.exists():
        return config.DEFAULT_MAX_LENGTH
    chosen = json.loads(path.read_text(encoding="utf-8"))
    return chosen.get(model_key, config.DEFAULT_MAX_LENGTH)


def prepare_datasets(frames, tokenizer, max_length):
    """Tokenize each split into a Hugging Face dataset."""
    datasets = {}
    for split_name, frame in frames.items():
        dataset = Dataset.from_pandas(
            frame[["text", "label_id"]].rename(columns={"label_id": "labels"}),
            preserve_index=False,
        )
        datasets[split_name] = dataset.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )
    return datasets


def subsample_train(frames, fraction, seed):
    """Return frames with a class-stratified fraction of the training split."""
    if fraction >= 1.0:
        return frames
    train, _ = train_test_split(
        frames["train"],
        train_size=fraction,
        stratify=frames["train"]["label_id"],
        random_state=seed,
    )
    return {**frames, "train": train.reset_index(drop=True)}



def run_training(model_key, frames, params, label2id, full_run=False, save_dir=None):
    """Fine-tune one model and return its validation results.

    Short search runs train for a fixed number of epochs and keep no
    checkpoints. Full runs use early stopping on validation macro-F1, reload
    the best epoch and optionally save the model.
    """
    set_seed(params["seed"])
    model_name = config.MODEL_NAMES[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    datasets = prepare_datasets(frames, tokenizer, params["max_length"])

    id2label = {index: label for label, index in label2id.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id
    )
    weights = compute_class_weights(
        frames["train"]["label_id"].to_numpy(), params["alpha"], len(label2id)
    )

    steps_per_epoch = math.ceil(len(datasets["train"]) / params["batch_size"])
    warmup_steps = int(config.WARMUP_RATIO * steps_per_epoch * params["epochs"])

    work_dir = tempfile.mkdtemp()
    arguments = TrainingArguments(
        output_dir=work_dir,
        num_train_epochs=params["epochs"],
        per_device_train_batch_size=params["batch_size"],
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        learning_rate=params["learning_rate"],
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=warmup_steps,
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch" if full_run else "no",
        save_total_limit=1,
        load_best_model_at_end=full_run,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        group_by_length=True,
        seed=params["seed"],
        report_to="none",
    )
    callbacks = (
        [EarlyStoppingCallback(early_stopping_patience=config.EARLY_STOPPING_PATIENCE)]
        if full_run
        else []
    )
    trainer = WeightedTrainer(
        model=model,
        args=arguments,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        class_weights=weights,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start
    peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0

    history = trainer.state.log_history
    evaluations = [entry for entry in history if "eval_macro_f1" in entry]
    best = max(evaluations, key=lambda entry: entry["eval_macro_f1"])
    result = {
        "best_macro_f1": round(best["eval_macro_f1"], 4),
        "best_accuracy": round(best["eval_accuracy"], 4),
        "best_epoch": round(best["epoch"], 2),
        "train_seconds": round(train_seconds, 1),
        "peak_gpu_mb": round(peak_gpu_mb, 1),
        "history": history,
    }

    if full_run:
        output = trainer.predict(datasets["validation"])
        predicted = np.argmax(output.predictions, axis=-1)
        per_class = f1_score(output.label_ids, predicted, average=None)
        result["validation_per_class_f1"] = [round(float(value), 4) for value in per_class]
        if save_dir is not None:
            trainer.save_model(str(save_dir))
            tokenizer.save_pretrained(str(save_dir))

    shutil.rmtree(work_dir, ignore_errors=True)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def evaluate_configs(model_key, name, configs, tag):
    """Run every config as a short training run and save the results table."""
    label2id = load_label2id(name)
    frames_cache = {}
    rows = []
    for params in configs:
        level = params["level"]
        if level not in frames_cache:
            frames_cache[level] = load_splits(name, level)
        frames = subsample_train(frames_cache[level], params["fraction"], params["seed"])
        result = run_training(model_key, frames, params, label2id)
        rows.append({**params, **{key: result[key] for key in METRIC_KEYS}})
        print(
            f"{tag}: {({k: v for k, v in params.items() if k in ('level', 'alpha', 'learning_rate', 'batch_size', 'seed', 'fraction', 'epochs')})} "
            f"-> macro_f1={result['best_macro_f1']}"
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(config.METRICS_DIR / f"{name}_{model_key}_{tag}.csv", index=False)
    return frame


def aggregate_seeds(frame, keys):
    """Average results over seeds for each setting and sort by macro-F1."""
    summary = (
        frame.groupby(keys, dropna=False)
        .agg(
            macro_f1_mean=("best_macro_f1", "mean"),
            macro_f1_std=("best_macro_f1", "std"),
            train_seconds=("train_seconds", "mean"),
        )
        .reset_index()
    )
    return summary.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def build_configs(base_params, variations, seeds, fraction, epochs):
    """Combine base parameters with each variation and each seed."""
    return [
        {**base_params, **variation, "seed": seed, "fraction": fraction, "epochs": epochs}
        for variation in variations
        for seed in seeds
    ]


def search_preprocessing(model_key, name, base_params, seeds=(config.SEED,)):
    """Compare cleaning levels with short runs for one transformer."""
    variations = [{"level": level} for level in LEVELS]
    configs = build_configs(
        base_params, variations, seeds, config.SEARCH_FRACTION, config.SEARCH_EPOCHS
    )
    results = evaluate_configs(model_key, name, configs, "preprocessing")
    return results, aggregate_seeds(results, ["level"])


def search_alpha(model_key, name, base_params, seeds=(config.SEED,)):
    """Search the class-weight exponent alpha with short runs."""
    variations = [{"alpha": alpha} for alpha in config.ALPHA_GRID]
    configs = build_configs(
        base_params, variations, seeds, config.SEARCH_FRACTION, config.SEARCH_EPOCHS
    )
    results = evaluate_configs(model_key, name, configs, "alpha")
    return results, aggregate_seeds(results, ["alpha"])


def successive_halving(model_key, name, base_params, rounds=config.HALVING_ROUNDS):
    """Search learning rate and batch size with successive halving.

    Each round trains the surviving candidates on a larger share of the data
    for more epochs and keeps only the best ones for the next round.
    """
    candidates = list(
        ParameterGrid({"learning_rate": config.LEARNING_RATES, "batch_size": config.BATCH_SIZES})
    )
    keys = list(candidates[0])
    all_results = []
    for index, (fraction, epochs, keep) in enumerate(rounds, start=1):
        configs = [
            {**base_params, **candidate, "fraction": fraction, "epochs": epochs}
            for candidate in candidates
        ]
        results = evaluate_configs(model_key, name, configs, f"halving_round{index}")
        results["round"] = index
        all_results.append(results)
        ranked = results.sort_values("best_macro_f1", ascending=False).head(keep)
        candidates = ranked[keys].to_dict("records")
    best = candidates[0]
    return {key: best[key] for key in keys}, pd.concat(all_results, ignore_index=True)


def plot_loss_curves(history, name, model_key, seed):
    """Plot training and validation loss per epoch and save the figure."""
    train = [(entry["epoch"], entry["loss"]) for entry in history if "loss" in entry]
    validation = [(entry["epoch"], entry["eval_loss"]) for entry in history if "eval_loss" in entry]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(*zip(*train), label="train loss", alpha=0.8)
    axis.plot(*zip(*validation), marker="o", label="validation loss")
    axis.set_xlabel("epoch")
    axis.set_ylabel("weighted cross-entropy")
    axis.set_title(f"{model_key} loss curves (seed {seed})")
    axis.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"{name}_{model_key}_loss_curves_seed{seed}.png", dpi=150)
    plt.close()


def run_final(model_key, name, params, save=True):
    """Train one model on the full training set with early stopping."""
    label2id = load_label2id(name)
    frames = load_splits(name, params["level"])
    run_params = {**params, "fraction": 1.0, "epochs": config.MAX_EPOCHS}
    save_dir = config.MODELS_DIR / model_key if save else None
    result = run_training(model_key, frames, run_params, label2id, full_run=True, save_dir=save_dir)

    plot_loss_curves(result["history"], name, model_key, params["seed"])
    record = {key: value for key, value in result.items() if key != "history"}
    record["params"] = run_params
    path = config.METRICS_DIR / f"{name}_{model_key}_final_seed{params['seed']}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    (config.METRICS_DIR / f"{name}_{model_key}_history_seed{params['seed']}.json").write_text(
        json.dumps(result["history"], indent=2), encoding="utf-8"
    )
    return record


def run_final_seeds(model_key, name, params, seeds=config.FINAL_SEEDS):
    """Repeat the final run over several seeds and report mean and std."""
    records = []
    for index, seed in enumerate(seeds):
        records.append(run_final(model_key, name, {**params, "seed": seed}, save=index == 0))
    scores = np.array([record["best_macro_f1"] for record in records])
    summary = {
        "model": model_key,
        "seeds": list(seeds),
        "macro_f1_per_seed": scores.tolist(),
        "macro_f1_mean": round(float(scores.mean()), 4),
        "macro_f1_std": round(float(scores.std(ddof=1)), 4) if len(scores) > 1 else 0.0,
        "train_seconds_mean": round(float(np.mean([r["train_seconds"] for r in records])), 1),
    }
    (config.METRICS_DIR / f"{name}_{model_key}_seeds_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary