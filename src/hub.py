from huggingface_hub import HfApi, login, snapshot_download

from src import config

MODEL_KEYS = ("marbert", "arabert", "camelbert")
REPO_NAME = "arabic-book-review-sentiment"


def ensure_model(model_key):
    """Download a model from the Hub into models/ if it is not already there."""
    target = config.MODELS_DIR / model_key
    if (target / "model.safetensors").exists():
        return target
    snapshot_download(
        repo_id=config.HUB_REPO,
        allow_patterns=[f"{model_key}/*"],
        local_dir=str(config.MODELS_DIR),
    )
    return target


def upload_models(private=False):
    """Upload the fine-tuned models to a Hugging Face Hub model repository."""
    login()
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{REPO_NAME}"
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    for model_key in MODEL_KEYS:
        api.upload_folder(
            folder_path=str(config.MODELS_DIR / model_key),
            path_in_repo=model_key,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["training_args.bin"],
        )
    return repo_id