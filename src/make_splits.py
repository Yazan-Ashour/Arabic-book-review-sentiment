import argparse
import json

from sklearn.model_selection import train_test_split

from src import config
from src.data import deduplicate, load_dataset, stratified_sample


def make_splits(name, max_samples=config.MAX_SAMPLES):
    """Create stratified train, validation and test CSV files for a dataset.

    Duplicates are removed before splitting, the sample is capped at
    `max_samples` rows, and the split is 80/10/10 with the fixed seed.
    """
    frame = load_dataset(name)
    frame, dedupe_stats = deduplicate(frame)

    if max_samples:
        frame = stratified_sample(frame, max_samples)

    labels = sorted(frame["label"].unique())
    label2id = {label: index for index, label in enumerate(labels)}
    frame = frame.assign(label_id=frame["label"].map(label2id)).reset_index(drop=True)

    holdout_ratio = 1 - config.TRAIN_RATIO
    train, holdout = train_test_split(
        frame,
        test_size=holdout_ratio,
        stratify=frame["label_id"],
        random_state=config.SEED,
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.5,
        stratify=holdout["label_id"],
        random_state=config.SEED,
    )

    splits = {"train": train, "validation": validation, "test": test}
    _check_no_overlap(splits)

    output_dir = config.SPLITS_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split in splits.items():
        split.to_csv(output_dir / f"{split_name}.csv", index=False, encoding="utf-8")

    summary = {
        "dataset": name,
        "seed": config.SEED,
        "max_samples": max_samples,
        "label2id": label2id,
        "dedupe": dedupe_stats,
        "sizes": {key: int(len(value)) for key, value in splits.items()},
        "class_counts": {
            key: value["label"].value_counts().to_dict() for key, value in splits.items()
        },
    }
    (output_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return splits, summary


def _check_no_overlap(splits):
    """Raise if any text appears in more than one split."""
    names = list(splits)
    texts = {name: set(splits[name]["text"]) for name in names}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = texts[first] & texts[second]
            if shared:
                raise ValueError(f"{len(shared)} texts shared between {first} and {second}")


def main():
    """Parse command line arguments and build the splits."""
    parser = argparse.ArgumentParser(description="Create stratified dataset splits.")
    parser.add_argument("--dataset", required=True, choices=list(config.DATASET_PATHS))
    parser.add_argument("--max-samples", type=int, default=config.MAX_SAMPLES)
    args = parser.parse_args()
    _, summary = make_splits(args.dataset, args.max_samples)
    print(json.dumps(summary["sizes"], indent=2))


if __name__ == "__main__":
    main()