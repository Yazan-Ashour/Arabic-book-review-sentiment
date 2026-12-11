import json
import re

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.preprocessing import clean_text

DIALECT_MARKERS = {
    "egyptian": ["ازاي", "كده", "دلوقتي", "مش", "ايه", "عشان", "برضو", "اوي"],
    "levantine": ["شو", "هيك", "بدي", "كتير", "هلق", "ليش", "منيح", "هاد"],
    "gulf": ["شلون", "وايد", "زين", "مره", "ابي", "وين", "الحين", "ليش"],
}

WORD_RE = re.compile(r"\w+")


def count_dialect_markers(text):
    """Return the dialect whose marker words appear most in a text, or None."""
    tokens = set(WORD_RE.findall(clean_text(text, "full")))
    scores = {
        dialect: len(tokens & {clean_text(word, "full") for word in words})
        for dialect, words in DIALECT_MARKERS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


def plot_class_distribution(frame, name):
    """Save a bar chart of class counts."""
    counts = frame["label"].value_counts()
    ax = counts.plot(kind="bar", figsize=(8, 4), title=f"{name}: class distribution")
    ax.set_ylabel("samples")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"{name}_class_distribution.png", dpi=150)
    plt.close()


def plot_length_distribution(frame, name):
    """Save histograms of character and word lengths."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    frame["char_len"].clip(upper=frame["char_len"].quantile(0.99)).plot(kind="hist", bins=50, ax=axes[0])
    axes[0].set_title("characters per text")
    frame["word_len"].clip(upper=frame["word_len"].quantile(0.99)).plot(kind="hist", bins=50, ax=axes[1])
    axes[1].set_title("words per text")
    figure.suptitle(f"{name}: text length distribution")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / f"{name}_length_distribution.png", dpi=150)
    plt.close()


def run_eda(frame, name, dedupe_stats, samples_per_class=3):
    """Run exploratory analysis, save figures and a summary JSON, print samples."""
    frame = frame.copy()
    frame["char_len"] = frame["text"].str.len()
    frame["word_len"] = frame["text"].str.split().str.len()

    sample_for_dialect = frame.sample(min(len(frame), 20000), random_state=config.SEED)
    dialect_series = sample_for_dialect["text"].map(count_dialect_markers)
    dialect_share = float(dialect_series.notna().mean())

    counts = frame["label"].value_counts()
    summary = {
        "dataset": name,
        "n_samples": int(len(frame)),
        "class_counts": counts.to_dict(),
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "char_length": frame["char_len"].describe().round(1).to_dict(),
        "word_length": frame["word_len"].describe().round(1).to_dict(),
        "dedupe": dedupe_stats,
        "dialect_marker_share_heuristic": round(dialect_share, 4),
        "dialect_marker_breakdown": dialect_series.value_counts(dropna=True).to_dict(),
    }

    plot_class_distribution(frame, name)
    plot_length_distribution(frame, name)

    path = config.METRICS_DIR / f"{name}_eda.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    for label, group in frame.groupby("label"):
        print(f"\n[{label}]")
        for text in group["text"].sample(min(samples_per_class, len(group)), random_state=config.SEED):
            print("-", text[:200].replace("\n", " "))

    return pd.Series(summary)