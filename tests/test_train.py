import pytest

from src.model import build_mlp


def test_mlp_output_shape():
    torch = pytest.importorskip("torch")
    model = build_mlp(hidden_units=32, activation="tanh")
    assert model(torch.zeros(4, 784)).shape == (4, 10)


@pytest.mark.skip(reason="TODO: enable once src.train.train_and_evaluate is implemented")
def test_one_tiny_training_run():
    """Train for 1 epoch on a small subset; check TrialResult fields are filled."""
