import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import clean_text


def _read_text_file(path):
    """Read a text file, ignoring undecodable bytes."""
    return path.read_text(encoding="utf-8", errors="ignore")


def _find_column(columns, candidates, fallback):
    """Return the first column whose lowercase name matches a candidate."""
    for column in columns:
        if str(column).strip().lower() in candidates:
            return column
    return fallback


def rating_to_sentiment(rating):
    """Map a 1-5 star rating to negative, neutral or positive."""
    rating = int(rating)
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"


def load_sanad(path):
    """Load SANAD from category folders of .txt files or from CSV files."""
    csv_files = sorted(path.rglob("*.csv"))
    if csv_files:
        frame = pd.concat(
            [pd.read_csv(file, encoding="utf-8") for file in csv_files],
            ignore_index=True,
        )
        text_col = _find_column(frame.columns, {"text", "article", "content"}, frame.columns[0])
        label_col = _find_column(frame.columns, {"label", "category", "class"}, frame.columns[-1])
        return pd.DataFrame(
            {"text": frame[text_col].astype(str), "label": frame[label_col].astype(str).str.lower()}
        )

    records = [
        {"text": _read_text_file(file), "label": file.parent.name.lower()}
        for file in path.rglob("*.txt")
    ]
    return pd.DataFrame(records)


def _read_tsv(path, **kwargs):
    """Read a tab-separated file trying utf-16 then utf-8."""
    for encoding in ("utf-16", "utf-8"):
        try:
            return pd.read_csv(path, sep="\t", encoding=encoding, quoting=3, **kwargs)
        except (UnicodeError, pd.errors.ParserError):
            continue
    raise ValueError(f"Could not parse {path}")


def load_hard(path):
    """Load HARD hotel reviews and map ratings to three sentiment classes."""
    frame = _read_tsv(path / config.HARD_FILENAME)
    rating_col = _find_column(frame.columns, {"rating"}, frame.columns[0])
    text_col = _find_column(frame.columns, {"review", "text", "review_text"}, frame.columns[-1])
    return pd.DataFrame(
        {
            "text": frame[text_col].astype(str),
            "label": frame[rating_col].map(rating_to_sentiment),
        }
    )


def load_labr(path):
    """Load LABR book reviews and map ratings to three sentiment classes."""
    frame = _read_tsv(
        path / config.LABR_FILENAME,
        header=None,
        names=["rating", "review_id", "user_id", "book_id", "text"],
    )
    return pd.DataFrame(
        {
            "text": frame["text"].astype(str),
            "label": frame["rating"].map(rating_to_sentiment),
        }
    )


LOADERS = {"sanad": load_sanad, "hard": load_hard, "labr": load_labr}


def load_dataset(name):
    """Load a dataset by name and drop empty texts."""
    path = config.DATASET_PATHS[name]
    if not path.exists():
        raise FileNotFoundError(f"{name} not found at {path}")
    frame = LOADERS[name](path)
    frame = frame.dropna(subset=["text", "label"])
    frame = frame[frame["text"].str.strip().str.len() > 0]
    return frame.reset_index(drop=True)


def deduplicate(frame):
    """Remove duplicate texts and texts that appear under conflicting labels.

    Duplicates are detected after full normalization. Returns the cleaned
    frame and a dictionary of counts for the decision log.
    """
    frame = frame.copy()
    frame["key"] = frame["text"].map(lambda text: clean_text(text, "full"))
    label_counts = frame.groupby("key")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)

    stats = {
        "rows_before": len(frame),
        "conflicting_texts": len(conflicting),
    }
    frame = frame[~frame["key"].isin(conflicting)]
    stats["exact_duplicates"] = int(frame.duplicated("key").sum())
    frame = frame.drop_duplicates("key").drop(columns="key")
    stats["rows_after"] = len(frame)
    return frame.reset_index(drop=True), stats


def stratified_sample(frame, size, seed=config.SEED):
    """Draw a class-stratified sample of at most `size` rows."""
    if len(frame) <= size:
        return frame
    sample, _ = train_test_split(
        frame, train_size=size, stratify=frame["label"], random_state=seed
    )
    return sample.reset_index(drop=True)

def load_splits(name, level="full", names=("train", "validation")):
    """Load saved split CSVs and apply text cleaning at the given level."""
    directory = config.SPLITS_DIR / name
    splits = {}
    for split_name in names:
        frame = pd.read_csv(directory / f"{split_name}.csv", encoding="utf-8")
        frame["text"] = frame["text"].map(lambda text: clean_text(text, level))
        splits[split_name] = frame
    return splits