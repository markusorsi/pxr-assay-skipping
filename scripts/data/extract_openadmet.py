"""Download the latest OpenADMET PXR and CYP challenge datasets."""

from datetime import date
from pathlib import Path
from urllib.request import urlretrieve

OUTPUT_DIR = Path("data/raw/external/openadmet")

DATASETS = {
    "openadmet/pxr-challenge-train-test": (
        "pxr-challenge_TRAIN.csv",
        "pxr-challenge_TEST_PHASE_1_UNBLINDED.csv",
        "pxr-challenge_TEST_PHASE_2_UNBLINDED.csv",
    ),
    "openadmet/cyp-challenge-train-test": (
        "cyp-challenge-TRAIN_inhibition.csv",
        "cyp-challenge-TRAIN_TDI.csv",
        "cyp-challenge-TEST-BLINDED.csv",
    ),
}


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = date.today().strftime("%Y%m%d")

    for dataset, filenames in DATASETS.items():
        for filename in filenames:
            url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{filename}"
            output_path = OUTPUT_DIR / f"{tag}-{filename}"
            urlretrieve(url, output_path)
            print(output_path)
