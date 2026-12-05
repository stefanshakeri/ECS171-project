"""Build the data files for the browser version of the web demo (webapp/artifact/).

    python scripts/build_web_artifact.py

Writes, for each dataset, a grayscale PNG "sheet" of 28x28 images (100 per row) and a
JSON file with the labels and the split sizes; plus the prompt text and search space the
page uses, and the recorded runs it can replay. Images come from the same fixed split the
experiment uses (src/data.load_splits, split_seed 0): the first N training images, the
first images of the validation split and the first images of the official test set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_splits  # noqa: E402
from src.search_space import SearchSpace  # noqa: E402
from webapp import recordings  # noqa: E402

OUT = ROOT / "webapp" / "artifact"
SIZES = {"train": 5000, "val": 2000, "test": 2000}
PER_ROW = 100


def sheet(X: np.ndarray) -> Image.Image:
    n = len(X)
    rows = (n + PER_ROW - 1) // PER_ROW
    img = np.zeros((rows * 28, PER_ROW * 28), dtype=np.uint8)
    for i, x in enumerate(X):
        r, c = divmod(i, PER_ROW)
        img[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = x.reshape(28, 28)
    return Image.fromarray(img, mode="L")


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for name in ("mnist", "fashion_mnist"):
        s = load_splits(name, root=ROOT / "data", download=True)
        parts, labels = [], {}
        for split, ds in (("train", s.train), ("val", s.val), ("test", s.test)):
            X, y = ds.tensors
            k = SIZES[split]
            parts.append((X[:k].numpy() * 255).round().astype(np.uint8))
            labels[split] = "".join(str(int(v)) for v in y[:k])
        X = np.concatenate(parts)
        sheet(X).save(OUT / "data" / f"{name}.png", optimize=True)
        (OUT / "data" / f"{name}.json").write_text(json.dumps(
            {"per_row": PER_ROW, "sizes": SIZES, "labels": labels}))
        print(f"{name}: {len(X)} images -> {(OUT / 'data' / f'{name}.png').stat().st_size / 1e6:.2f} MB")

    space = SearchSpace.load()
    prompts = {p.stem: p.read_text().strip() for p in (ROOT / "src" / "prompts").glob("*.txt")}
    (OUT / "data" / "experiment.json").write_text(json.dumps({
        "search_space": space.spec, "describe": space.describe(), "fixed": space.fixed,
        "prompts": {k: prompts[k] for k in ("system", "error", "flag")},
    }, indent=1))
    recs = recordings.catalog()
    (OUT / "data" / "recordings.json").write_text(json.dumps(
        {"list": [{k: v for k, v in r.items() if k != "lanes"} for r in recs.values()],
         "runs": recs}, separators=(",", ":")))
    print(f"{len(recs)} recordings")


if __name__ == "__main__":
    main()
