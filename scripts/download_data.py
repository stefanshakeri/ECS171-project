"""Download MNIST and Fashion-MNIST into data/ (run once) and print the split sizes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATASETS, load_splits  # noqa: E402

if __name__ == "__main__":
    for name in DATASETS:
        s = load_splits(name, download=True)
        print(f"{name:14s} train={len(s.train):>6d}  val={len(s.val):>6d}  test={len(s.test):>6d}")
