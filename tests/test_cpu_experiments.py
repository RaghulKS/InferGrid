import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def experiment():
    path = Path(__file__).parents[1] / "scripts/cpu_experiments.py"
    spec = importlib.util.spec_from_file_location("cpu_experiments", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "change",
    [
        {"workers": [1, 1]},
        {"workers": [4]},
        {"policies": ["unknown"]},
        {"arrival_rates": [float("nan")]},
        {"arrival_rates": [0.0]},
        {"requests": True},
        {"concurrency": 100000},
    ],
)
def test_bounded_experiment_configuration(experiment, change):
    with pytest.raises(ValueError):
        experiment.ExperimentConfig.model_validate(change).checked()


def test_existing_evidence_is_not_overwritten(experiment, tmp_path):
    evidence = tmp_path / "suite.json"
    evidence.write_text("retained")
    with pytest.raises(ValueError, match="output must be empty"):
        experiment.run({"edge_only": True}, tmp_path)
    assert evidence.read_text() == "retained"
