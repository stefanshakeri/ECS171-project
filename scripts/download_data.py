"""Download MNIST and Fashion-MNIST into data/ (run once)."""
from pathlib import Path

from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    for cls in (datasets.MNIST, datasets.FashionMNIST):
        for train in (True, False):
            ds = cls(str(ROOT), train=train, download=True)
            print(f"{cls.__name__:13s} {'train' if train else 'test ':5s} {len(ds):>6d} images")
