r"""Tests for the run names and the training configurations of heimdall.tools."""

import importlib.util
import pytest
import torch
import types

from pathlib import Path

from heimdall.model.autoencoders import AutoEncoder
from heimdall.tools import generate_run_name, load_configuration
from heimdall.training import averaged_weights, get_scheduler, has_converged


def test_generate_run_name_same_id() -> None:
    r"""Determines if the jobs of a same training share their name, unlike two trainings."""

    assert generate_run_name("ENC", run_id="1_0") == generate_run_name("ENC", run_id="1_0")
    assert generate_run_name("ENC", run_id="1_0") != generate_run_name("ENC", run_id="2_0")


def test_load_configuration_base(tmp_path: Path) -> None:
    r"""Determines if a file inherits its common file, its own values replacing the common ones."""

    (tmp_path / "common.yml").write_text(
        'State:\n  "saving" : [true]\nTraining:\n  "a" : [1]\n  "b" : [2]\n'
    )
    (tmp_path / "file.yml").write_text(
        'Base : "common.yml"\nTraining:\n  "b" : [3]\nModel:\n  "c" : [4]\n'
    )

    config = load_configuration(tmp_path / "file.yml")

    assert len(config) == 1
    assert config[0] == {
        "State": {"saving": True},
        "Training": {"a": 1, "b": 3},
        "Model": {"c": 4},
    }


def test_load_configuration_experiments() -> None:
    r"""Determines if every configuration of the experiments is complete, with whole validation batches."""

    folder = Path(__file__).parents[1] / "experiments"
    paths = [p for p in sorted(folder.glob("*/**/*.yml")) if p.name != "common.yml"]

    assert len(paths) >= 6
    for path in paths:
        for config in load_configuration(path):
            training = config["Training"] | config.get("Finetune", {})

            assert "Base" not in config
            assert training["samples_validation"] % training["batch_size_per_gpu"] == 0
            assert training["stopping_window"] == 16
            assert training["schedule"] in ("cosine", "inverse_sqrt")
            assert 0 < training["ema_decay"] < 1
            assert set(config) <= {"WandB", "State", "Training", "Finetune", "Model"}


def test_has_converged_typical() -> None:
    r"""Determines if losses within the threshold over the window stop the training, and moving ones do not."""

    flat = [1.0, 0.5, 0.2001, 0.2, 0.2002, 0.2001]

    assert has_converged(flat, window=4, threshold=0.005)
    assert not has_converged(flat, window=5, threshold=0.005)
    assert not has_converged(flat, window=4, threshold=0.0001)


def test_has_converged_short() -> None:
    r"""Determines if a history shorter than the window never stops the training."""

    assert not has_converged([0.2, 0.2], window=3, threshold=0.01)
    assert not has_converged([], window=3, threshold=0.01)


def load_script(folder: str) -> types.ModuleType:
    r"""Load the training script of an experiment folder as a module, the folder not being a package."""

    path = Path(__file__).parents[1] / "experiments" / folder / "train.py"
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_hide_typical() -> None:
    r"""Determines if every source, none and a part of them are given about as often as asked."""

    hide = load_script("processor-meanflow").hide
    y = {name: torch.ones(4000, 1, 1, 1, 1) for name in ("a", "b", "c")}
    given = torch.cat(list(hide(y, [0.5, 0.25, 0.25], torch.Generator().manual_seed(0)).values()))
    given = given.view(3, 4000).sum(dim=0)

    # A random part gives every source, or none, once in eight
    assert abs((given == 3).float().mean() - (0.5 + 0.25 / 8)) < 0.03
    assert abs((given == 0).float().mean() - (0.25 + 0.25 / 8)) < 0.03


def test_hide_edge() -> None:
    r"""Determines if the observations are left as they are when always given, and all 0 when never."""

    hide = load_script("processor-meanflow").hide
    y = {"a": torch.randn(8, 2, 3, 4, 5)}
    generator = torch.Generator().manual_seed(0)

    assert torch.equal(hide(y, [1.0, 0.0, 0.0], generator)["a"], y["a"])
    assert (hide(y, [0.0, 1.0, 0.0], generator)["a"] == 0).all()
    assert hide({}, [0.5, 0.25, 0.25], generator) == {}


@pytest.mark.integration
def test_load_matching_typical(tmp_path: Path) -> None:
    r"""Determines if a deeper autoencoder takes the weights of a shallower one, level by level from the surface."""

    script = load_script("autoencoders")
    small = {
        "modality": "wind_asc",
        "lat_channels": 8,
        "coarsening": 1,
        "hid_channels": [4, 8],
        "hid_blocks": [1, 1],
        "kernel_size": 3,
        "stride": 2,
    }
    large = small | {"hid_channels": [4, 8, 16], "hid_blocks": [1, 1, 1]}
    source, target = AutoEncoder(small, small), AutoEncoder(large, large)
    torch.save(source.state_dict(), tmp_path / "model.pth")

    loaded = script.load_matching(target, tmp_path, torch.device("cpu"))
    first = next(iter(source.state_dict()))

    assert 0 < len(loaded) < len(target.state_dict())
    assert torch.equal(target.state_dict()[first], source.state_dict()[first])


def test_get_scheduler_inverse_sqrt() -> None:
    r"""Determines if the learning rate warms up, stays at its peak, then decays as an inverse square root."""

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = get_scheduler(
        optimizer,
        {
            "schedule": "inverse_sqrt",
            "learning_rate_start": 0.1,
            "learning_rate_peak": 1.0,
            "warmup_steps": 10,
            "reference_steps": 100,
        },
    )

    rates = []
    for _ in range(401):
        rates.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()

    assert abs(rates[0] - 0.1) < 1e-6
    assert abs(rates[10] - 1.0) < 1e-6
    assert abs(rates[100] - 1.0) < 1e-6
    assert abs(rates[400] - 0.5) < 1e-6


def test_averaged_weights_typical() -> None:
    r"""Determines if a model holds its averaged weights inside the block only, and none when not averaged."""

    parameters = [torch.nn.Parameter(torch.ones(3))]
    average = [torch.zeros(3)]

    with averaged_weights(parameters, average):
        assert parameters[0].eq(0).all()
    assert parameters[0].eq(1).all()

    with averaged_weights(parameters, None):
        assert parameters[0].eq(1).all()


def test_has_converged_rising() -> None:
    r"""Determines if it stops a validation loss rising over the whole window, even by more than the threshold."""

    rising = [0.5, 0.4, 0.6, 0.7, 0.8]

    assert has_converged(rising, window=3, threshold=0.005)
    assert not has_converged([0.5, 0.6, 0.4, 0.7, 0.8], window=3, threshold=0.005)
