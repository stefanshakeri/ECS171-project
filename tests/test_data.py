"""Data split tests. Skipped unless torch is installed and the data is downloaded
(python scripts/download_data.py)."""
import pytest

torch = pytest.importorskip("torch")

from src.data import DATASETS, DEFAULT_ROOT, load_splits  # noqa: E402

needs_data = pytest.mark.skipif(
    not (DEFAULT_ROOT / "MNIST").exists() or not (DEFAULT_ROOT / "FashionMNIST").exists(),
    reason="datasets not downloaded",
)


@needs_data
@pytest.mark.parametrize("name", list(DATASETS))
def test_shapes_and_ranges(name):
    s = load_splits(name, download=False)
    assert (len(s.train), len(s.val), len(s.test)) == (50_000, 10_000, 10_000)
    X, y = s.train.tensors
    assert X.shape == (50_000, 784) and X.dtype == torch.float32
    assert 0.0 <= X.min() and X.max() <= 1.0
    assert set(y.unique().tolist()) == set(range(10))


@needs_data
def test_split_is_deterministic_and_disjoint():
    a = load_splits("mnist", download=False, split_seed=0)
    b = load_splits("mnist", download=False, split_seed=0)
    c = load_splits("mnist", download=False, split_seed=1)
    assert torch.equal(a.val.tensors[0], b.val.tensors[0])
    assert not torch.equal(a.val.tensors[0], c.val.tensors[0])
    # train and val rows come from disjoint indices: no val image appears in train
    train_rows = {r.numpy().tobytes() for r in a.train.tensors[0][:5000]}
    assert not any(r.numpy().tobytes() in train_rows for r in a.val.tensors[0][:500])


@needs_data
def test_subsample_and_standardize():
    s = load_splits("mnist", download=False, train_subsample=10_000, standardize=True)
    assert len(s.train) == 10_000 and len(s.val) == 10_000
    assert abs(s.train.tensors[0].mean().item()) < 1e-4
