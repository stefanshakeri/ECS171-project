"""aggregate.py and plots.py on small synthetic runs (no downloads, no API key)."""
import json

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.utils.data import TensorDataset  # noqa: E402

from analysis import plots  # noqa: E402
from analysis.aggregate import (accuracy_table, by_method, load_logs,  # noqa: E402
                                normalized_configs)
from analysis.aggregate import main as aggregate_main  # noqa: E402
from src.optimizers import METHODS  # noqa: E402
from src.run_experiment import DEFAULT_CONFIG, run  # noqa: E402
from src.search_space import SearchSpace  # noqa: E402
from tests.test_llm_optimizer import FakeClient  # noqa: E402

GOOD = {"learning_rate": 0.1, "hidden_units": 32, "batch_size": 100,
        "l2_penalty": 0.0, "activation": "tanh"}


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    """Two datasets x (random, llm_error) x 2 seeds, 4 trials each, plus one incomplete run."""
    out = tmp_path_factory.mktemp("logs")
    cfg = yaml.safe_load(open(DEFAULT_CONFIG))
    cfg["checkpoints"] = [2, 4]
    g = torch.Generator().manual_seed(0)
    protos = torch.rand(10, 784, generator=g)

    def make(n):
        y = torch.randint(0, 10, (n,), generator=g)
        return TensorDataset((protos[y] + 0.3 * torch.randn(n, 784, generator=g)).clamp(0, 1), y)
    splits = (make(400), make(150), make(150))
    space = SearchSpace.load()
    for ds in ("mnist", "fashion_mnist"):
        for seed in (0, 1):
            run("random", ds, seed, 4, cfg, 1, out, splits, verbose=False)
            client = FakeClient(json.dumps(GOOD))
            opt = METHODS["llm_error"](space, seed=seed, dataset=ds, total_trials=4, client=client)
            run("llm_error", ds, seed, 4, cfg, 1, out, splits, optimizer=opt, space=space,
                verbose=False)
    (out / "mnist_random_seed9.jsonl").write_text(
        (out / "mnist_random_seed0.jsonl").read_text().splitlines()[0] + "\n")  # no final line
    return out


def test_load_logs_skips_incomplete(logs):
    with pytest.warns(UserWarning, match="incomplete"):
        trials, runs = load_logs(logs)
    assert len(runs) == 8 and len(trials) == 32
    assert set(runs.method) == {"random", "llm_error"}
    assert {"best_val_at_2", "best_val_at_4", "fail_high_loss"} <= set(runs.columns)
    assert trials.groupby("run_id").trial.max().eq(4).all()


def test_by_method_and_table(logs):
    with pytest.warns(UserWarning):
        _, runs = load_logs(logs)
    bm = by_method(runs)
    assert len(bm) == 4 and (bm.n_runs == 2).all()
    # a run where every trial failed has no best_val_acc; count reflects that
    assert (bm.best_val_acc_count <= bm.n_runs).all()
    table = accuracy_table(runs, checkpoints=[2, 4])
    assert table.count("\n") == 2 + 4 and "±" in table


def test_normalized_configs_in_unit_cube(logs):
    with pytest.warns(UserWarning):
        trials, _ = load_logs(logs)
    Z = normalized_configs(trials)
    assert Z.shape == (len(trials), 5)
    assert np.nanmin(Z) >= 0 and np.nanmax(Z) <= 1


def test_aggregate_cli_writes_outputs(logs, tmp_path):
    with pytest.warns(UserWarning):
        aggregate_main(["--logs", str(logs), "--out", str(tmp_path)])
    for f in ("trials.csv", "runs.csv", "by_method.csv", "accuracy_table.md"):
        assert (tmp_path / f).stat().st_size > 0


def test_all_figures_render(logs, tmp_path):
    with pytest.warns(UserWarning):
        paths = plots.make_all(logs, tmp_path)
    assert [p.name for p in paths] == ["efficiency_curves.png", "failure_rates.png",
                                       "cumulative_failures.png", "last_failure.png",
                                       "hparam_focus.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_plots_handle_empty_dir(tmp_path):
    assert plots.make_all(tmp_path, tmp_path / "figs") == []
