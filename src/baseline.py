import json
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.data import load_splits
from src.preprocessing import LEVELS

DEFAULT_FEATURE_PARAMS = {
    "word_ngram": (1, 2),
    "char_ngram": (2, 5),
    "sublinear_tf": True,
    "min_df": 2,
}

FEATURE_GRID = {
    "word_ngram": [(1, 1), (1, 2)],
    "char_ngram": [(2, 5), (3, 6)],
    "sublinear_tf": [True, False],
    "min_df": [2],
}

MODEL_GRID = [
    {"model": ["logreg"], "C": [0.3, 1, 3, 10], "class_weight": [None, "balanced"]},
    {"model": ["linear_svm"], "C": [0.03, 0.1, 0.3, 1], "class_weight": [None, "balanced"]},
]


def build_features(word_ngram, char_ngram, sublinear_tf, min_df):
    """Build a combined word and character TF-IDF feature extractor."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=word_ngram,
                    min_df=min_df,
                    sublinear_tf=sublinear_tf,
                    max_features=150000,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram,
                    min_df=min_df,
                    sublinear_tf=sublinear_tf,
                    max_features=300000,
                ),
            ),
        ]
    )


def build_classifier(model, C, class_weight):
    """Build a logistic regression or linear SVM classifier."""
    if model == "logreg":
        return LogisticRegression(C=C, class_weight=class_weight, max_iter=1000)
    return LinearSVC(C=C, class_weight=class_weight, max_iter=5000, random_state=config.SEED)


def score_predictions(y_true, y_pred):
    """Return accuracy and macro-F1 rounded for reporting."""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
    }


def run_preprocessing_ablation(name):
    """Compare raw, light and full cleaning with a fixed baseline on validation."""
    rows = []
    for level in LEVELS:
        splits = load_splits(name, level)
        train, validation = splits["train"], splits["validation"]

        features = build_features(**DEFAULT_FEATURE_PARAMS)
        x_train = features.fit_transform(train["text"])
        x_validation = features.transform(validation["text"])

        classifier = build_classifier("logreg", 1.0, "balanced")
        classifier.fit(x_train, train["label_id"])
        predictions = classifier.predict(x_validation)

        rows.append(
            {
                "level": level,
                "n_features": x_train.shape[1],
                **score_predictions(validation["label_id"], predictions),
            }
        )

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    path = config.METRICS_DIR / f"{name}_baseline_preprocessing_ablation.json"
    path.write_text(results.to_json(orient="records", indent=2), encoding="utf-8")
    return results


def run_baseline_search(name, level):
    """Run a two-stage grid search for the TF-IDF baseline on validation.

    Stage 1 searches the feature settings with a fixed classifier. Stage 2
    searches the classifier settings on the best features. Every candidate is
    fitted on train only and scored on validation, which is equivalent to a
    grid search over a PredefinedSplit with refit disabled.
    """
    splits = load_splits(name, level)
    train, validation = splits["train"], splits["validation"]
    y_train, y_validation = train["label_id"], validation["label_id"]

    trials = []
    best = {"macro_f1": -1.0}

    for feature_params in ParameterGrid(FEATURE_GRID):
        features = build_features(**feature_params)
        x_train = features.fit_transform(train["text"])
        x_validation = features.transform(validation["text"])
        classifier = build_classifier("logreg", 1.0, "balanced")
        classifier.fit(x_train, y_train)
        scores = score_predictions(y_validation, classifier.predict(x_validation))
        trials.append({"stage": 1, **feature_params, "model": "logreg", "C": 1.0,
                       "class_weight": "balanced", **scores})
        if scores["macro_f1"] > best["macro_f1"]:
            best = {
                "macro_f1": scores["macro_f1"],
                "feature_params": feature_params,
                "features": features,
                "x_train": x_train,
                "x_validation": x_validation,
            }

    best_model = {"macro_f1": -1.0}
    for model_params in ParameterGrid(MODEL_GRID):
        classifier = build_classifier(**model_params)
        start = time.perf_counter()
        classifier.fit(best["x_train"], y_train)
        fit_seconds = time.perf_counter() - start
        predictions = classifier.predict(best["x_validation"])
        scores = score_predictions(y_validation, predictions)
        trials.append({"stage": 2, **best["feature_params"], **model_params, **scores})
        if scores["macro_f1"] > best_model["macro_f1"]:
            best_model = {
                "macro_f1": scores["macro_f1"],
                "model_params": model_params,
                "classifier": classifier,
                "fit_seconds": round(fit_seconds, 2),
                "predictions": predictions,
            }

    per_class = f1_score(y_validation, best_model["predictions"], average=None)
    summary = {
        "dataset": name,
        "preprocessing_level": level,
        "feature_params": {k: list(v) if isinstance(v, tuple) else v
                           for k, v in best["feature_params"].items()},
        "model_params": best_model["model_params"],
        "validation": score_predictions(y_validation, best_model["predictions"]),
        "validation_per_class_f1": [round(value, 4) for value in per_class],
        "fit_seconds": best_model["fit_seconds"],
        "n_trials": len(trials),
    }

    trials_frame = pd.DataFrame(trials)
    trials_frame.to_csv(config.METRICS_DIR / f"{name}_baseline_trials.csv", index=False)
    (config.METRICS_DIR / f"{name}_baseline_best.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pipeline = Pipeline(
        [("features", best["features"]), ("classifier", best_model["classifier"])]
    )
    model_dir = config.MODELS_DIR / "baseline"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / f"{name}_baseline.joblib")

    return summary, trials_frame