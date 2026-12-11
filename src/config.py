from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SPLITS_DIR = ROOT_DIR / "data" / "splits"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

for directory in (PROCESSED_DIR, SPLITS_DIR, FIGURES_DIR, METRICS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATASET_PATHS = {
    "sanad": RAW_DIR / "sanad",
    "hard": RAW_DIR / "hard",
    "labr": RAW_DIR / "labr",
}

HARD_FILENAME = "unbalanced-reviews.txt"
LABR_FILENAME = "reviews.tsv"

PILOT_SAMPLE_SIZE = 20000
PILOT_TEST_SIZE = 0.2
MIN_CLASSES = 3
MIN_SAMPLES = 5000
HEADROOM_THRESHOLD = 0.95

MAX_SAMPLES = 60000
TRAIN_RATIO = 0.8

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "arabert": "aubmindlab/bert-base-arabertv02",
    "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    "marbert": "UBC-NLP/MARBERTv2",
}

LENGTH_PERCENTILE = 95
MAX_LENGTH_CAP = 512
DEFAULT_MAX_LENGTH = 256

ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
LEARNING_RATES = [1e-5, 2e-5, 3e-5, 5e-5]
BATCH_SIZES = [16, 32]

WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_EPOCHS = 6
EARLY_STOPPING_PATIENCE = 2
EVAL_BATCH_SIZE = 64

SEARCH_FRACTION = 0.25
SEARCH_EPOCHS = 2
HALVING_ROUNDS = [(0.25, 1, 4), (0.6, 2, 2), (1.0, 3, 1)]
FINAL_SEEDS = (42, 43, 44)

BASE_TRAINING_PARAMS = {
    "alpha": 0.5,
    "learning_rate": 2e-5,
    "batch_size": 32,
    "seed": SEED,
    "level": "full",
    "fraction": 1.0,
    "epochs": 3,
}

PREDICTIONS_DIR = RESULTS_DIR / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP_SAMPLES = 1000
LATENCY_WARMUP = 10
LATENCY_RUNS = 100
THROUGHPUT_TEXTS = 128
THROUGHPUT_BATCH = 32

ERROR_ANALYSIS_DIR = RESULTS_DIR / "error_analysis"
ERROR_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL = "marbert"
ERROR_SAMPLE_SIZE = 24
ERROR_TOP_CONFIDENT = 10
ERROR_MIN_PER_PAIR = 3
SHORT_TEXT_WORDS = 5
HIGH_CONFIDENCE = 0.9
ERROR_TAGS = ["ambiguous", "label_noise", "dialect", "very_short", "sarcasm_negation", "model_error", "other"]

HUB_REPO = "Yazan-Ashour/arabic-book-review-sentiment"