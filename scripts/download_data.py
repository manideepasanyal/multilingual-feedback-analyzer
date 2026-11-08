"""Download the raw datasets into data/raw/ (git-ignored).

Each dataset is pinned to an exact Hugging Face commit ("revision"), so
re-running this script always yields byte-identical files. The SHA-256
checksums printed at the end let you confirm that.

Usage:
    python scripts/download_data.py
"""

import hashlib
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

DATASETS = {
    # German Deutsche Bahn customer feedback. Licence: CC BY-NC 4.0
    "germeval2017": {
        "repo": "uhhlt/GermEval2017",
        "revision": "99da66e994364c565ff980960c83fc9039f81266",
        "files": ["train-2017-09-15.tsv", "test_syn-2017-09-15.tsv"],
    },
    # English US airline tweets. Licence: CC BY-NC-SA 4.0
    "airline_tweets": {
        "repo": "osanseviero/twitter-airline-sentiment",
        "revision": "dec17e9391b767791e3808a655654467605a9d49",
        "files": ["Tweets.csv"],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(repo: str, revision: str, filename: str, target: Path) -> None:
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, target)


def main() -> None:
    for name, spec in DATASETS.items():
        folder = RAW_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename in spec["files"]:
            target = folder / filename
            if target.exists():
                print(f"Already present: {target.relative_to(RAW_DIR)}")
            else:
                download(spec["repo"], spec["revision"], filename, target)
            print(f"  sha256 {sha256(target)[:16]}...  {target.relative_to(RAW_DIR)}")


if __name__ == "__main__":
    main()
