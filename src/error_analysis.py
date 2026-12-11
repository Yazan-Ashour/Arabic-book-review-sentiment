import json

import pandas as pd

from src import config
from src.data import load_splits
from src.eda import count_dialect_markers
from src.evaluate import class_names, prediction_path


def build_error_frame(name, model_key):
    """Join test texts with a model's predictions and return all and wrong rows."""
    labels = dict(enumerate(class_names(name)))
    predictions = pd.read_csv(prediction_path(name, model_key))
    test = load_splits(name, "raw", names=("test",))["test"].reset_index(drop=True)

    aligned = len(test) == len(predictions) and (
        test["label_id"].to_numpy() == predictions["y_true"].to_numpy()
    ).all()
    if not aligned:
        raise ValueError("predictions are not aligned with the test split")

    frame = pd.DataFrame(
        {
            "row_id": predictions["row_id"],
            "text": test["text"],
            "true_label": predictions["y_true"].map(labels),
            "predicted_label": predictions["y_pred"].map(labels),
            "confidence": predictions["confidence"].round(3),
        }
    )
    errors = frame[frame["true_label"] != frame["predicted_label"]].copy()
    errors["error_pair"] = errors["true_label"] + " -> " + errors["predicted_label"]
    errors["n_words"] = errors["text"].str.split().str.len()
    errors["flag_short"] = errors["n_words"] <= config.SHORT_TEXT_WORDS
    errors["flag_dialect"] = errors["text"].map(count_dialect_markers).notna()
    errors["flag_high_confidence"] = errors["confidence"] >= config.HIGH_CONFIDENCE
    return frame, errors


def allocate_quotas(pair_counts, total, minimum):
    """Split a sample size across error pairs, proportionally with a floor."""
    quotas = (pair_counts / pair_counts.sum() * total).round().astype(int)
    quotas = quotas.clip(lower=minimum).clip(upper=pair_counts)
    while quotas.sum() > total and quotas.max() > minimum:
        quotas[quotas.idxmax()] -= 1
    return quotas


def sample_errors(errors, total, top_confident, seed=config.SEED):
    """Draw the most confident errors plus a stratified sample of the rest."""
    confident = errors.sort_values("confidence", ascending=False).head(top_confident)
    remaining = errors.drop(confident.index)
    quotas = allocate_quotas(
        remaining["error_pair"].value_counts(), total, config.ERROR_MIN_PER_PAIR
    )
    stratified = pd.concat(
        [
            remaining[remaining["error_pair"] == pair].sample(quota, random_state=seed)
            for pair, quota in quotas.items()
        ]
    )
    sample = pd.concat(
        [
            confident.assign(source="top_confidence"),
            stratified.assign(source="stratified"),
        ]
    )
    sample["error_type"] = ""
    sample["notes"] = ""
    return sample.sample(frac=1, random_state=seed).reset_index(drop=True)


def sample_path(name, model_key):
    """Return the path of the error sample file."""
    return config.ERROR_ANALYSIS_DIR / f"{name}_{model_key}_error_sample.csv"


def create_error_sample(name, model_key=config.BEST_MODEL):
    """Create the error sample CSV for manual tagging and a summary of all errors."""
    path = sample_path(name, model_key)
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it only if you want to lose your tags")

    frame, errors = build_error_frame(name, model_key)
    sample = sample_errors(errors, config.ERROR_SAMPLE_SIZE, config.ERROR_TOP_CONFIDENT)
    sample.to_csv(path, index=False, encoding="utf-8-sig")

    summary = {
        "model": model_key,
        "n_test": int(len(frame)),
        "n_errors": int(len(errors)),
        "error_rate": round(len(errors) / len(frame), 4),
        "pair_counts": errors["error_pair"].value_counts().to_dict(),
        "share_short": round(float(errors["flag_short"].mean()), 4),
        "share_dialect_markers": round(float(errors["flag_dialect"].mean()), 4),
        "share_high_confidence": round(float(errors["flag_high_confidence"].mean()), 4),
        "sample_size": int(len(sample)),
    }
    summary_path = config.ERROR_ANALYSIS_DIR / f"{name}_{model_key}_error_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return sample, summary


def summarize_tags(name, model_key=config.BEST_MODEL):
    """Count manual error tags overall and by sampling source."""
    tagged = pd.read_csv(sample_path(name, model_key), encoding="utf-8-sig")
    tagged["error_type"] = tagged["error_type"].fillna("").astype(str).str.strip().str.lower()

    untagged = int((tagged["error_type"] == "").sum())
    if untagged:
        raise ValueError(f"{untagged} rows are still untagged")
    invalid = sorted(set(tagged["error_type"]) - set(config.ERROR_TAGS))
    if invalid:
        raise ValueError(f"unknown tags: {invalid}")

    table = pd.crosstab(tagged["error_type"], tagged["source"], margins=True)
    table.to_csv(
        config.ERROR_ANALYSIS_DIR / f"{name}_{model_key}_tag_counts.csv", encoding="utf-8-sig"
    )
    return table