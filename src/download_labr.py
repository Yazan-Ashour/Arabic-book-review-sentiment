import urllib.request

from src import config

LABR_URL = "https://raw.githubusercontent.com/mohamedadaly/LABR/master/data/reviews.tsv"
EXPECTED_MIN_ROWS = 60000


def download_labr(force=False):
    """Download the LABR reviews file into data/raw/labr and validate it."""
    target_dir = config.DATASET_PATHS["labr"]
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / config.LABR_FILENAME

    if target.exists() and not force:
        print(f"already exists: {target}")
    else:
        print(f"downloading {LABR_URL}")
        urllib.request.urlretrieve(LABR_URL, target)

    with target.open(encoding="utf-8") as file:
        n_rows = sum(1 for _ in file)

    if n_rows < EXPECTED_MIN_ROWS:
        raise RuntimeError(f"unexpected row count {n_rows}, the download may be incomplete")

    print(f"saved {n_rows} rows to {target}")
    return target


if __name__ == "__main__":
    download_labr()