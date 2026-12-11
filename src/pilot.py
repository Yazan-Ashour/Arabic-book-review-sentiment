import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from src import config
from src.data import deduplicate, load_dataset, stratified_sample
from src.preprocessing import clean_text


def build_pilot_model():
    """Build a TF-IDF (word and char) plus logistic regression pipeline."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200000, sublinear_tf=True
                ),
            ),
        ]
    )
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
    return Pipeline([("features", features), ("classifier", classifier)])


def run_pilot_for_dataset(name):
    """Run the baseline pilot on one dataset and return a summary dictionary."""
    frame = load_dataset(name)
    frame, dedupe_stats = deduplicate(frame)
    class_counts = frame["label"].value_counts()

    sample = stratified_sample(frame, config.PILOT_SAMPLE_SIZE)
    texts = sample["text"].map(lambda text: clean_text(text, "full"))
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        sample["label"],
        test_size=config.PILOT_TEST_SIZE,
        stratify=sample["label"],
        random_state=config.SEED,
    )

    model = build_pilot_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    macro_f1 = f1_score(y_test, predictions, average="macro")
    n_classes = int(class_counts.size)
    n_samples = int(len(frame))
    imbalance_ratio = float(class_counts.max() / class_counts.min())

    return {
        "dataset": name,
        "n_classes": n_classes,
        "n_samples_after_dedupe": n_samples,
        "imbalance_ratio": round(imbalance_ratio, 2),
        "class_counts": class_counts.to_dict(),
        "dedupe": dedupe_stats,
        "pilot_accuracy": round(accuracy_score(y_test, predictions), 4),
        "pilot_macro_f1": round(macro_f1, 4),
        "eligible": n_classes >= config.MIN_CLASSES and n_samples >= config.MIN_SAMPLES,
        "has_headroom": macro_f1 < config.HEADROOM_THRESHOLD,
    }


def run_pilot(names=None):
    """Run the pilot on every available dataset and save the results."""
    names = names or list(config.DATASET_PATHS)
    results = []
    for name in names:
        if not config.DATASET_PATHS[name].exists():
            print(f"skipping {name}: not found at {config.DATASET_PATHS[name]}")
            continue
        print(f"running pilot on {name}")
        results.append(run_pilot_for_dataset(name))

    output_path = config.METRICS_DIR / "dataset_pilot.json"
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    candidates = [r for r in results if r["eligible"] and r["has_headroom"]]
    recommended = min(candidates, key=lambda r: r["pilot_macro_f1"])["dataset"] if candidates else None
    return results, recommended