import json

import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoTokenizer

from src import config
from src.data import load_splits

LENGTH_THRESHOLDS = (128, 256, 512)


def measure_token_lengths(texts, tokenizer):
    """Return the token count of every text without truncation."""
    encodings = tokenizer(
        list(texts),
        truncation=False,
        add_special_tokens=True,
        return_attention_mask=False,
        return_token_type_ids=False,
        verbose=False,
    )
    return np.array([len(ids) for ids in encodings["input_ids"]])


def choose_max_length(lengths, percentile=config.LENGTH_PERCENTILE, cap=config.MAX_LENGTH_CAP):
    """Round the chosen percentile of token lengths up to a multiple of 16."""
    value = int(np.ceil(np.percentile(lengths, percentile) / 16) * 16)
    return min(value, cap)


def run_token_length_analysis(name, model_keys, level="full"):
    """Measure token lengths per tokenizer, choose max lengths and save the report."""
    train = load_splits(name, level, names=("train",))["train"]
    report = {}
    chosen = {}

    figure, axes = plt.subplots(1, len(model_keys), figsize=(5 * len(model_keys), 4), squeeze=False)
    for axis, key in zip(axes[0], model_keys):
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAMES[key])
        lengths = measure_token_lengths(train["text"], tokenizer)
        max_length = choose_max_length(lengths)
        chosen[key] = max_length
        report[key] = {
            "mean": round(float(lengths.mean()), 1),
            "p50": int(np.percentile(lengths, 50)),
            "p90": int(np.percentile(lengths, 90)),
            "p95": int(np.percentile(lengths, 95)),
            "p99": int(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
            "truncated_share": {
                str(limit): round(float((lengths > limit).mean()), 4) for limit in LENGTH_THRESHOLDS
            },
            "chosen_max_length": max_length,
        }
        axis.hist(np.clip(lengths, 0, 600), bins=60)
        axis.axvline(max_length, color="red", linestyle="--", label=f"max_length={max_length}")
        axis.set_title(key)
        axis.set_xlabel("tokens")
        axis.legend()

    figure.suptitle(f"{name}: token length distribution (train)")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"{name}_token_lengths.png", dpi=150)
    plt.close()

    (config.METRICS_DIR / f"{name}_token_length_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (config.METRICS_DIR / f"{name}_max_length.json").write_text(
        json.dumps(chosen, indent=2), encoding="utf-8"
    )
    return report