import random

import pytest

from src.search_space import InvalidConfig, SearchSpace


@pytest.fixture
def space():
    return SearchSpace.load()


def test_samples_are_valid(space):
    rng = random.Random(0)
    for _ in range(1000):
        cfg = space.sample(rng)
        assert space.validate(cfg) == cfg


def test_sampling_is_seeded(space):
    a = [space.sample(random.Random(42)) for _ in range(5)]
    b = [space.sample(random.Random(42)) for _ in range(5)]
    assert a == b


def test_rejects_out_of_range(space):
    cfg = space.sample(random.Random(0))
    cfg["learning_rate"] = 100.0
    with pytest.raises(InvalidConfig):
        space.validate(cfg)


def test_rejects_missing_key(space):
    cfg = space.sample(random.Random(0))
    del cfg["activation"]
    with pytest.raises(InvalidConfig):
        space.validate(cfg)


def test_rejects_bad_categorical(space):
    cfg = space.sample(random.Random(0))
    cfg["activation"] = "swish"
    with pytest.raises(InvalidConfig):
        space.validate(cfg)


def test_blind_round_trip(space):
    cfg = space.sample(random.Random(0))
    blind = space.to_blind(cfg)
    assert set(blind) == {"x1", "x2", "x3", "x4", "x5"}
    assert space.from_blind(blind) == cfg


def test_matches_plan_section_5(space):
    assert space.names == ["learning_rate", "hidden_units", "batch_size", "l2_penalty", "activation"]
    assert [p["blind_name"] for p in space.spec.values()] == ["x1", "x2", "x3", "x4", "x5"]
    assert space.fixed["hidden_layers"] == 1 and space.fixed["optimizer"] == "sgd"


def test_zero_l2_is_valid(space):
    cfg = space.sample(random.Random(0))
    cfg["l2_penalty"] = 0
    assert space.validate(cfg)["l2_penalty"] == 0.0


def test_describe_blind_leaks_nothing(space):
    text = space.describe(blind=True)
    for name in space.names:
        assert name not in text
    for p in space.spec.values():
        assert p["description"] not in text
    assert "x1" in text and "x5" in text
